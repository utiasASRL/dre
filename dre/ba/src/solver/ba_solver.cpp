#include <ba/solver/ba_solver.hpp>
#include <iostream>
#include <fstream>
#include <string>
#include <limits>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <omp.h>
#include <unsupported/Eigen/SparseExtra>
#include <ba/utils/io_utils.hpp>

namespace ba {

namespace {
// MemAvailable from /proc/meminfo, 0 if unknown
double available_memory_gb() {
    std::ifstream meminfo("/proc/meminfo");
    std::string key;
    double kb = 0.0;
    std::string unit;
    while (meminfo >> key >> kb >> unit) {
        if (key == "MemAvailable:") return kb * 1024.0 / 1e9;
    }
    return 0.0;
}


using TileKey = std::pair<int, int>;

TileKey tile_of(double x, double y, double tile_size) {
    return {static_cast<int>(std::floor(x / tile_size)), static_cast<int>(std::floor(y / tile_size))};
}

// Whether a scan at (x, y) observing up to reach metres overlaps the tile
bool scan_overlaps(double x, double y, double reach, const TileKey& key, double tile_size) {
    const double min_x = key.first * tile_size;
    const double min_y = key.second * tile_size;
    return x + reach >= min_x && x - reach < min_x + tile_size &&
           y + reach >= min_y && y - reach < min_y + tile_size;
}

// Scans that can measure points in each square cell, by index and in order
class ScanLookup {
public:
    ScanLookup(const std::vector<std::shared_ptr<Scan>>& scans, double range) : cell_(range / 4.0) {
        const double reach = range + 0.01;
        for (size_t k = 0; k < scans.size(); ++k) {
            const Eigen::Vector2d p = scans[k]->pose2d().r_ab_inb();
            const TileKey lo = tile_of(p.x() - reach, p.y() - reach, cell_);
            const TileKey hi = tile_of(p.x() + reach, p.y() + reach, cell_);
            for (int ix = lo.first; ix <= hi.first; ++ix) {
                for (int iy = lo.second; iy <= hi.second; ++iy) {
                    const double dx = std::max({0.0, ix * cell_ - p.x(), p.x() - (ix + 1) * cell_});
                    const double dy = std::max({0.0, iy * cell_ - p.y(), p.y() - (iy + 1) * cell_});
                    if (dx * dx + dy * dy <= reach * reach) {
                        cells_[{ix, iy}].push_back(static_cast<int>(k));
                    }
                }
            }
        }
    }

    const std::vector<int>& at(double x, double y) const {
        const auto it = cells_.find(tile_of(x, y, cell_));
        return it == cells_.end() ? empty_ : it->second;
    }

private:
    double cell_;
    std::map<TileKey, std::vector<int>> cells_;
    std::vector<int> empty_;
};

}  // namespace

void DrBASolver::tile_problem() {
    std::cout << "Tiling problem..." << std::endl;
    tiles_.clear();

    const auto all_voxel_keys = voxel_map_.get_sorted_keys();
    const std::vector<int> scan_ids = scan_manager_.get_all_scan_ids();

    // Keyframes that fit in the memory budget, after the solve's dense matrices (shared and per
    // thread), images being decoded and the rest of the process
    double budget_gb = full_opts_.ba_opts.optimization_opts.max_memory_gb;
    if (budget_gb <= 0.0) {
        budget_gb = 0.8 * available_memory_gb();
        std::cout << "Using 80% of available memory: " << budget_gb << " GB" << std::endl;
    }
    if (budget_gb > 0.0) {
        std::size_t scan_bytes = 0;
        std::size_t read_bytes = 0;
        for (int scan_id : scan_ids) {
            const auto scan = scan_manager_.get_scan(scan_id);
            scan_bytes = std::max(scan_bytes, scan->data_bytes());
            read_bytes = std::max(read_bytes, scan->read_bytes());
        }
        const int threads = omp_get_max_threads();
        const double states = 3.0 * static_cast<double>(scan_manager_.num_active_scans());
        const double fixed_gb = ((threads + 2) * states * states * sizeof(double) +
                                 threads * static_cast<double>(read_bytes) +
                                 voxel_map_.size() * 64.0) / 1e9 + 0.2;
        const double scan_gb = static_cast<double>(scan_bytes) / 1e9;
        if (budget_gb - fixed_gb < scan_gb) {
            throw std::runtime_error("max_memory_gb (" + std::to_string(budget_gb) + ") is below the " +
                                     std::to_string(fixed_gb) + " GB needed besides keyframes");
        }
        scan_manager_.set_max_loaded_scans(static_cast<std::size_t>((budget_gb - fixed_gb) / scan_gb));
        std::cout << "Memory budget " << budget_gb << " GB: " << fixed_gb << " GB fixed, "
                  << scan_manager_.max_loaded_scans() << " keyframes of " << scan_gb * 1e3 << " MB" << std::endl;
    }
    const std::size_t max_loaded = scan_manager_.max_loaded_scans();

    if (scan_ids.size() <= max_loaded) {
        tiles_.push_back({all_voxel_keys, scan_ids});
        std::cout << "All " << scan_ids.size() << " scans fit in memory: one tile." << std::endl;
        return;
    }

    // Scans measure up to max_dist, plus a margin for pose updates
    const double reach = full_opts_.ba_opts.frame_processing_opts.max_dist + 10.0;
    std::vector<Eigen::Vector2d> scan_xy;
    scan_xy.reserve(scan_ids.size());
    for (int scan_id : scan_ids) {
        scan_xy.push_back(scan_manager_.get_scan(scan_id)->pose2d().r_ab_inb());
    }
    std::vector<std::pair<double, double>> voxel_xy;
    voxel_xy.reserve(all_voxel_keys.size());
    for (const auto& key : all_voxel_keys) {
        voxel_xy.push_back(voxel_map_.voxel_to_coord(key));
    }

    // Largest tile size whose fullest tile fits in memory, from the scan positions only
    const double min_tile_size = 4.0 * voxel_map_.res();
    double tile_size = 100.0;
    std::size_t max_scans_in_tile = 0;
    while (true) {
        std::set<TileKey> occupied;
        for (const auto& [x, y] : voxel_xy) {
            occupied.insert(tile_of(x, y, tile_size));
        }
        max_scans_in_tile = 0;
        for (const auto& key : occupied) {
            std::size_t count = 0;
            for (const auto& p : scan_xy) {
                count += scan_overlaps(p.x(), p.y(), reach, key, tile_size);
            }
            max_scans_in_tile = std::max(max_scans_in_tile, count);
        }
        if (max_scans_in_tile <= max_loaded) break;
        if (tile_size * 0.75 < min_tile_size) {
            throw std::runtime_error("Even " + std::to_string(tile_size) + " m tiles need " +
                                     std::to_string(max_scans_in_tile) + " scans in memory (" +
                                     std::to_string(max_loaded) + " fit): raise max_memory_gb or lower max_dist");
        }
        tile_size *= 0.75;
    }

    // Voxel keys are sorted, so each tile's keys stay sorted
    std::map<TileKey, Tile> tiles;
    for (std::size_t i = 0; i < all_voxel_keys.size(); ++i) {
        tiles[tile_of(voxel_xy[i].first, voxel_xy[i].second, tile_size)].voxel_indices.push_back(all_voxel_keys[i]);
    }
    std::size_t max_voxels_in_tile = 0;
    for (auto& [key, tile] : tiles) {
        for (std::size_t i = 0; i < scan_ids.size(); ++i) {
            if (scan_overlaps(scan_xy[i].x(), scan_xy[i].y(), reach, key, tile_size)) {
                tile.scan_ids.push_back(scan_ids[i]);
            }
        }
        if (tile.scan_ids.empty()) continue;
        max_voxels_in_tile = std::max(max_voxels_in_tile, tile.voxel_indices.size());
        tiles_.push_back(std::move(tile));
    }
    std::cout << "Tiling complete: " << tiles_.size() << " tiles of " << tile_size << " m." << std::endl;
    std::cout << "Max scans in a tile: " << max_scans_in_tile << " (" << max_loaded << " fit in memory)" << std::endl;
    std::cout << "Max voxels in a tile: " << max_voxels_in_tile << std::endl;
}

void DrBASolver::construct_problem() {
    // Ensure problem is initialized
    if (!problem_.is_initialized()) {
        problem_.initialize();
    }
    // Tile problem if not already done
    if (tiles_.empty()) {
        tile_problem();
    }

    // Set up timer
    auto start_time = std::chrono::high_resolution_clock::now();
    double rel_pose_prior_time = 0.0;
    double avg_per_voxel_time = 0.0;

    // Check that tiling has been done
    if (tiles_.empty()) {
        throw std::runtime_error("Error: DrBASolver::construct_problem called before tiling the problem.");
    }

    // Load in constants
    std::vector<int> scan_id_list = scan_manager_.get_all_scan_ids();
    int states_size = scan_manager_.num_active_scans() * 3; // SE2 poses with first pose fixed

    // Reset cost
    cost_ = 0.0;

    int voxels_size = static_cast<int>(voxel_map_.size());

    // Initialize matrices
    lhs_.setZero(states_size, states_size);
    rhs_.setZero(states_size);

    // Load in relative SE2 pose priors
    auto rel_pose_start_time = std::chrono::high_resolution_clock::now();
    if (opts_.use_pose_prior) {
        for (const auto& prior : pose_priors_) {
            int scan_id_a = prior.first.first;
            int scan_id_b = prior.first.second;

            // Make sure both scans are in the current problem
            if (scan_manager_.has_scan(scan_id_a) == false ||
                scan_manager_.has_scan(scan_id_b) == false) {
                continue;
            }

            lgmath::se2::Transformation T_prior = prior.second.toSE2();
            // T_prior is the transform from scan A to scan B
            // Load in poses
            lgmath::se2::Transformation T_a = scan_manager_.get_scan(scan_id_a)->pose2d();
            lgmath::se2::Transformation T_b = scan_manager_.get_scan(scan_id_b)->pose2d();
            // Compute error
            lgmath::se2::Transformation T_err = T_prior * (T_b.inverse() * T_a).inverse();
            Eigen::Matrix<double, 3, 1> err_vec = T_err.vec();
            // Compute Jacobians
            Eigen::Matrix<double, 3, 3> Ad_T_b_inv = T_b.inverse().adjoint();
            Eigen::Matrix<double, 3, 3> d_e_d_Ta = Ad_T_b_inv;
            Eigen::Matrix<double, 3, 3> d_e_d_Tb = - Ad_T_b_inv;
            // Weight by prior covariance
            Eigen::Vector3d prior_std_diag;
            prior_std_diag << opts_.rel_pose_prior_translation_std, opts_.rel_pose_prior_translation_std,
                                opts_.rel_pose_prior_rotation_std * M_PI / 180.0;
            int num_steps = scan_id_b - scan_id_a;
            prior_std_diag *= static_cast<double>(num_steps); // Scale covariance with number of steps
            Eigen::Matrix3d prior_cov_sqrt_inv = prior_std_diag.cwiseInverse().asDiagonal();
            // Weight Jacobians and error
            d_e_d_Ta = prior_cov_sqrt_inv * d_e_d_Ta;
            d_e_d_Tb = prior_cov_sqrt_inv * d_e_d_Tb;
            Eigen::Matrix<double, 3, 1> err_vec_weighted = prior_cov_sqrt_inv * err_vec;
            // Assemble into H and J
            // Get scan index from scan id
            int state_idx_a = -1;
            int state_idx_b = -1;
            for (std::size_t idx = 0; idx < scan_id_list.size(); ++idx) {
                if (scan_id_list[idx] == scan_id_a) {
                    state_idx_a = (idx - 1) * 3;
                }
                if (scan_id_list[idx] == scan_id_b) {
                    state_idx_b = (idx - 1) * 3;
                }
            }

            if (state_idx_a < 0 && state_idx_b < 0) {
                // Something is wrong!
                throw std::runtime_error("Both scans in prior are fixed poses.");
            }

            if (state_idx_a < 0) {
                // First pose is fixed, only assemble for b
                lhs_.block<3,3>(state_idx_b, state_idx_b) += d_e_d_Tb.transpose() * d_e_d_Tb;
                rhs_.segment<3>(state_idx_b) += d_e_d_Tb.transpose() * err_vec_weighted;
            } else {
                // a, a contribution
                lhs_.block<3,3>(state_idx_a, state_idx_a) += d_e_d_Ta.transpose() * d_e_d_Ta;
                // b, b contribution
                lhs_.block<3,3>(state_idx_b, state_idx_b) += d_e_d_Tb.transpose() * d_e_d_Tb;
                // a, b contribution
                lhs_.block<3,3>(state_idx_a, state_idx_b) += d_e_d_Ta.transpose() * d_e_d_Tb;
                // b, a contribution
                lhs_.block<3,3>(state_idx_b, state_idx_a) += d_e_d_Tb.transpose() * d_e_d_Ta;
                // rhs
                rhs_.segment<3>(state_idx_a) += d_e_d_Ta.transpose() * err_vec_weighted;
                rhs_.segment<3>(state_idx_b) += d_e_d_Tb.transpose() * err_vec_weighted;
            }

            cost_ += 0.5 * err_vec.norm();
        }
    }
    rel_pose_prior_time = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - rel_pose_start_time).count();

    // Per-thread accumulators, summed once after all tiles
    const int num_threads = omp_get_max_threads();
    std::vector<Eigen::MatrixXd> lhs_threads(num_threads);
    std::vector<Eigen::VectorXd> rhs_threads(num_threads);
    std::vector<double> cost_threads(num_threads, 0.0);
    #pragma omp parallel
    {
        const int t = omp_get_thread_num();
        lhs_threads[t].setZero(states_size, states_size);
        rhs_threads[t].setZero(states_size);
    }

    // One measurement of a voxel, weighted by its standard deviation
    struct Observation {
        double intensity;
        double weight;
        Eigen::Matrix<double, 1, 3> jacobian;
        int state;  // first state index, -1 for the fixed pose
    };

    for (const auto& tile : tiles_) {
        // Note this will fail if the tile does not fit in memory
        scan_manager_.load_data(tile.scan_ids);

        std::vector<std::shared_ptr<Scan>> tile_scans;
        std::vector<int> tile_states;
        for (int scan_id : tile.scan_ids) {
            const int scan_idx = scan_manager_.id_to_idx(scan_id);
            tile_scans.push_back(scan_manager_.get_scan(scan_id));
            tile_states.push_back(scan_idx > 0 ? (scan_idx - 1) * 3 : -1);
        }
        const ScanLookup lookup(tile_scans, full_opts_.ba_opts.frame_processing_opts.max_dist);

        const auto start_voxel_time = std::chrono::high_resolution_clock::now();
        #pragma omp parallel
        {
            const int t = omp_get_thread_num();
            Eigen::MatrixXd& lhs_t = lhs_threads[t];
            Eigen::VectorXd& rhs_t = rhs_threads[t];
            std::vector<Observation> obs;
            obs.reserve(tile_scans.size());

            #pragma omp for schedule(static)
            for (size_t v = 0; v < tile.voxel_indices.size(); ++v) {
                const auto& voxel_idx = tile.voxel_indices[v];
                const double voxel_x = static_cast<double>(voxel_idx.first) * voxel_map_.res();
                const double voxel_y = static_cast<double>(voxel_idx.second) * voxel_map_.res();

                obs.clear();
                for (const int k : lookup.at(voxel_x, voxel_y)) {
                    std::optional<Scan::Measurement> meas = tile_scans[k]->interpolate(voxel_x, voxel_y);
                    if (!meas.has_value()) {
                        continue;
                    }
                    const double inv_std = 1.0 / std::sqrt(meas->covariance);
                    obs.push_back({meas->intensity * inv_std, inv_std, meas->jacobian * inv_std, tile_states[k]});
                }
                if (obs.empty()) {
                    continue;
                }

                // Residual r = P b with P = w w^T / |w|^2 - I, so P^T P = I - w w^T / |w|^2
                double w_sq = 0.0;
                double w_dot_b = 0.0;
                for (const auto& o : obs) {
                    w_sq += o.weight * o.weight;
                    w_dot_b += o.weight * o.intensity;
                }
                const double mean = w_dot_b / w_sq;

                double residual_sq = 0.0;
                for (const auto& o : obs) {
                    const double r = o.intensity - o.weight * mean;  // (P^T P b)_k, equal to -(P b)_k
                    residual_sq += r * r;
                    if (o.state >= 0) {
                        rhs_t.segment<3>(o.state) += o.jacobian.transpose() * r;
                    }
                }
                cost_threads[t] += 0.5 * residual_sq;

                // Upper triangle of J^T P^T P J over the observing poses
                for (size_t k = 0; k < obs.size(); ++k) {
                    const int gk = obs[k].state;
                    if (gk < 0) {
                        continue;
                    }
                    for (size_t l = k; l < obs.size(); ++l) {
                        const int gl = obs[l].state;
                        if (gl < 0) {
                            continue;
                        }
                        const double ptp = (k == l ? 1.0 : 0.0) - obs[k].weight * obs[l].weight / w_sq;
                        if (gk <= gl) {
                            lhs_t.block<3, 3>(gk, gl).noalias() += ptp * obs[k].jacobian.transpose() * obs[l].jacobian;
                        } else {
                            lhs_t.block<3, 3>(gl, gk).noalias() += ptp * obs[l].jacobian.transpose() * obs[k].jacobian;
                        }
                    }
                }
            }
        }
        const auto end_voxel_time = std::chrono::high_resolution_clock::now();
        avg_per_voxel_time += std::chrono::duration<double>(end_voxel_time - start_voxel_time).count();
    }

    #pragma omp parallel for schedule(static)
    for (int col = 0; col < states_size; ++col) {
        for (int t = 0; t < num_threads; ++t) {
            lhs_.col(col) += lhs_threads[t].col(col);
        }
    }
    for (int t = 0; t < num_threads; ++t) {
        rhs_ += rhs_threads[t];
        cost_ += cost_threads[t];
    }

    // Finalize timing
    auto end_time = std::chrono::high_resolution_clock::now();
    avg_per_voxel_time = avg_per_voxel_time / static_cast<double>(voxels_size);
}

bool DrBASolver::solve() {
    // Small regularization for numerical stability
    lhs_ += 1e-8 * Eigen::MatrixXd::Identity(lhs_.rows(), lhs_.cols());

    // Solve
    del_x_ = - alpha_ * lhs_.selfadjointView<Eigen::Upper>().ldlt().solve(rhs_);

    std::cout << "alpha: " << alpha_
            << " |delta|: " << del_x_.norm()
            << " cost: " << cost_ << std::endl;

    return true;
}

void DrBASolver::update_poses() {
    // Update poses
    if (del_x_.size() == 0) {
        throw std::runtime_error("No pose updates available. Have you run solve()?");
    }
    if (del_x_.size() != (scan_manager_.num_scans() - 1) * 3) {
        throw std::runtime_error("Size of pose updates does not match number of scans.");
    }
    std::vector<int> scan_id_list = scan_manager_.get_all_scan_ids();
    std::vector<lgmath::se2::Transformation> updated_poses;
    std::vector<int64_t> timestamps;
    // Add first fixed pose to updated poses
    updated_poses.push_back(scan_manager_.get_scan(scan_id_list[0])->pose2d());
    timestamps.push_back(scan_manager_.get_scan(scan_id_list[0])->timestamp());
    for (int scan_idx = 1; scan_idx < scan_manager_.num_scans(); scan_idx++) {
        // Extract delta for this scan
        int state_idx = (scan_idx - 1) * 3;
        Eigen::Matrix<double, 3, 1> delta_xi = del_x_.segment<3>(state_idx);
        // Load in scan and update pose
        auto scan = scan_manager_.get_scan(scan_id_list[scan_idx]);
        scan->update_pose(delta_xi);
        updated_poses.push_back(scan->pose2d());
        timestamps.push_back(scan->timestamp());
    }
    // Update map poses
    voxel_map_.set_poses(timestamps, updated_poses);
}

void DrBASolver::update_map() {
    std::cout << "Updating map..." << std::endl;
    // Ensure problem is initialized
    if (!problem_.is_initialized()) {
        problem_.initialize();
    }
    // Tile problem if not already done
    if (tiles_.empty()) {
        tile_problem();
    }
    // Zero out voxel map
    voxel_map_.zero_out();

    std::cout << "Looping over tiles..." << std::endl;
    // Print number of threads
    std::cout << "Using " << omp_get_max_threads() << " threads." << std::endl;

    // Loop through each tile
    for (const auto& tile : tiles_) {
        // Load in data for scans in this tile
        // Note this will fail if the tile does not fit in memory
        scan_manager_.load_data(tile.scan_ids);

        std::vector<std::shared_ptr<Scan>> tile_scans;
        for (int scan_id : tile.scan_ids) {
            tile_scans.push_back(scan_manager_.get_scan(scan_id));
        }
        const ScanLookup lookup(tile_scans, full_opts_.ba_opts.frame_processing_opts.max_dist);

        // Loop through all voxels in this tile
        #pragma omp parallel for schedule(static)
        for (size_t v = 0; v < tile.voxel_indices.size(); ++v) {
            const auto& voxel_idx = tile.voxel_indices[v];
            double voxel_x = static_cast<double>(voxel_idx.first) * voxel_map_.res();
            double voxel_y = static_cast<double>(voxel_idx.second) * voxel_map_.res();
            
            // Use local Jacobian with only active states
            int max_scans = tile.scan_ids.size();
            Eigen::VectorXd B = Eigen::VectorXd::Zero(max_scans);
            Eigen::VectorXd weighted_ones = Eigen::VectorXd::Zero(max_scans);
            int scan_count = 0;

            for (const int k : lookup.at(voxel_x, voxel_y)) {
                std::optional<Scan::Measurement> interp_meas = tile_scans[k]->interpolate(voxel_x, voxel_y);
                // If scan is outside coverage, no intensity will be provided
                if (!interp_meas.has_value()) {
                    continue;
                }
                double meas_cov = interp_meas->covariance;
                // Assemble into local Jacobian
                B(scan_count) = interp_meas->intensity / std::sqrt(meas_cov);
                weighted_ones(scan_count) = 1.0 / std::sqrt(meas_cov);
                scan_count++;
            }
            
            if (scan_count == 0) {
                // No scans cover this voxel
                continue;
            }
            
            // Trim to actual scan count
            B.conservativeResize(scan_count);
            weighted_ones.conservativeResize(scan_count);

            // Update voxel intensity
            double new_intensity = (weighted_ones.transpose() * B)(0,0) / (weighted_ones.transpose() * weighted_ones)(0,0);
            voxel_map_.at(voxel_idx) = new_intensity;
        }
    }

    // Unload all scans
    scan_manager_.unload_all_data();
}

void DrBASolver::optimize() {
    // Ensure problem is initialized
    if (!problem_.is_initialized()) {
        problem_.initialize();
    }

    // Initialize timer stuff
    double avg_construct_time = 0.0;
    double avg_solve_time = 0.0;
    double avg_update_time = 0.0;
    auto start = std::chrono::high_resolution_clock::now();
    auto end = start;

    // Tile the problem
    tile_problem();
    end =  std::chrono::high_resolution_clock::now();
    std::cout << "Number of tiles: " << tiles_.size() << std::endl;
    std::cout << "Tiling time: " << std::chrono::duration<double>(end - start).count() << " s" << std::endl;

    int num_cost_rises = 0;

    for (int iter = 0; iter < opts_.max_iterations; iter++) {
        std::cout << "Iteration " << iter << " / " << opts_.max_iterations << std::endl;

        // Construct problem
        start = std::chrono::high_resolution_clock::now();
        construct_problem();
        end =  std::chrono::high_resolution_clock::now();
        avg_construct_time += std::chrono::duration<double>(end - start).count();

        if (iter > 0 && cost_ > prev_cost_) {
            if (num_cost_rises >= opts_.max_cost_increases) {
                result_.add_cost(cost_, false, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN());
                std::cout << "Stopping optimization due to repeated cost increases." << std::endl;
                // Revert to the best poses
                del_x_ = -del_x_;
                update_poses();
                cost_ = prev_cost_;
                break;
            }
            num_cost_rises++;

            // Undo previous update
            del_x_ = -del_x_;
            update_poses();

            // Recompute full del_x
            del_x_ /= -alpha_;

            // Reduce alpha
            alpha_ *= std::pow(0.5, num_cost_rises);

            // Compute new step
            del_x_ *= alpha_;

            // Try a new update!
            update_poses();
            result_.add_cost(cost_, false, alpha_, del_x_.norm());

            // Retry with new step
            iter--;
            std::cout << "Cost increased. Reducing step size to alpha: " << alpha_ << " and retrying..." << std::endl;
            continue;
        } else {
            // Solve normally
            num_cost_rises = 0;
            // Solve problem, skip updating if solve failed
            start = std::chrono::high_resolution_clock::now();
            bool success = solve();
            end =  std::chrono::high_resolution_clock::now();
            avg_solve_time += std::chrono::duration<double>(end - start).count();
            if (!success) continue;
            result_.add_cost(cost_, true, alpha_, del_x_.norm());
        }

        // Update poses
        start = std::chrono::high_resolution_clock::now();
        update_poses();
        end =  std::chrono::high_resolution_clock::now();
        avg_update_time += std::chrono::duration<double>(end - start).count();

        // std::cout << "Cost: " << cost_ << std::endl;
        std::cout << "----------------------------------------" << std::endl;
        std::cout << "Cost: " << cost_ << " | |delta|: " << del_x_.norm() << std::endl;
        std::cout << "Average Times (s): Construct Problem: " << (avg_construct_time / static_cast<double>(iter + 1))
                  << " | Solve: " << (avg_solve_time / static_cast<double>(iter + 1))
                  << " | Update Poses: " << (avg_update_time / static_cast<double>(iter + 1)) << std::endl;
        std::cout << "Scan loading so far: " << scan_manager_.load_seconds() << " s for "
                  << scan_manager_.num_loads() << " scans" << std::endl;
        result_.save_full_result();

        if (iter != 0 && (del_x_.norm() < opts_.convergence_tol || std::abs(prev_cost_ - cost_) < opts_.convergence_tol)) {
            std::cout << "Converged from: " << ((del_x_.norm() < opts_.convergence_tol ) ? "small pose update." : "small cost change.") << std::endl;
            break;
        }
        // Only overwrite prev_cost if we are not retrying due to cost increase
        if (cost_ < prev_cost_) {
            prev_cost_ = cost_;
        }
    }

    std::cout << "Final Cost: " << cost_ << std::endl;

    // Update map
    update_map();   
}


} // namespace ba