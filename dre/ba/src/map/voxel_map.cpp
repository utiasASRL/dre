#include <ba/map/voxel_map.hpp>
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <lgmath/so2/Rotation.hpp>

namespace ba {

VoxelMap::VoxelMap(double res) : res_(res) {}
VoxelMap::VoxelMap(const std::string& filepath) {
    load_from_file(filepath);
}

VoxelMap::Coord VoxelMap::voxel_to_coord(Index idx) const {
    double x = static_cast<double>(idx.first) * res_;
    double y = static_cast<double>(idx.second) * res_;
    return {x, y};
}

auto VoxelMap::index(double x, double y) const -> Index {
	const int32_t a = static_cast<int32_t>(std::floor(x / res_));
	const int32_t b = static_cast<int32_t>(std::floor(y / res_));
	return {a, b};
}

std::size_t VoxelMap::size() const { return voxels_.size(); }

void VoxelMap::add_single_voxel(int32_t a, int32_t b, double intensity) {
    if (voxels_.contains({a, b})) return;
	voxels_[{a, b}] = intensity;
}

void VoxelMap::add_single_voxel(double x, double y, double intensity) {
    const Index ab = index(x, y);
    if (voxels_.contains(ab)) return;
    voxels_[ab] = intensity;
}

void VoxelMap::zero_out() {
	for (auto& kv : voxels_) kv.second = 0.0;
}

void VoxelMap::randomize(uint32_t seed) {
	std::mt19937 rng(seed == 0 ? std::random_device{}() : seed);
	std::uniform_real_distribution<double> dist(0.0, 1.0);
	for (auto& kv : voxels_) kv.second = dist(rng);
}

void VoxelMap::overwrite(Scan& scan) {
    for (const auto& kv : voxels_) {
        double voxel_x = static_cast<double>(kv.first.first) * res_;
        double voxel_y = static_cast<double>(kv.first.second) * res_;
        // Interpolate intensity and Jacobian
        std::optional<Scan::Measurement> interp_meas = scan.interpolate(voxel_x, voxel_y);
        // If scan is outside coverage, no intensity will be provided
        if (!interp_meas.has_value()) {
            continue;
        }

        double I_meas = interp_meas->intensity;
        voxels_[kv.first] = I_meas;
    }
}

void VoxelMap::init_voxel(Index idx) {
    if (contains(idx)) return;
    voxels_.emplace(idx, 0.0);
    // Update bounds
    if (size() == 1) {
        Coord coord = voxel_to_coord(idx);
        x_bounds_ = {coord.first, coord.first};
        y_bounds_ = {coord.second, coord.second};
    } else {
        Coord coord = voxel_to_coord(idx);
        x_bounds_.first = std::min(x_bounds_.first, coord.first);
        x_bounds_.second = std::max(x_bounds_.second, coord.first);
        y_bounds_.first = std::min(y_bounds_.first, coord.second);
        y_bounds_.second = std::max(y_bounds_.second, coord.second);
    }
}

void VoxelMap::set_poses(const std::vector<int64_t>& timestamps, const std::vector<lgmath::se2::Transformation>& poses) {
    if (timestamps.size() != poses.size()) {
        throw std::invalid_argument("VoxelMap::set_poses: number of timestamps and poses differ");
    }
    pose_timestamps_ = timestamps;
    poses_ = poses;
}

void VoxelMap::init_map(const lgmath::se3::Transformation& pose, double max_dist, int64_t timestamp) {
    const Eigen::Matrix<double, 4, 4> pose_mat = pose.matrix();
	const double x_center = pose_mat(0, 3);
	const double y_center = pose_mat(1, 3);
	const auto center = index(x_center, y_center);
	const int32_t n = static_cast<int32_t>(std::ceil(max_dist / res_));
	for (int32_t da = -n; da <= n; ++da) {
		for (int32_t db = -n; db <= n; ++db) {
            if (std::sqrt(std::pow(da * res_, 2) + std::pow(db * res_, 2)) > max_dist) {
                continue;
            }
			const Index idx{center.first + da, center.second + db};
            init_voxel(idx);
		}
	}
    // Store pose
    poses_.push_back(pose.toSE2());
    pose_timestamps_.push_back(timestamp);
}

void VoxelMap::init_map(const lgmath::se2::Transformation& pose, double max_dist, int64_t timestamp) {
    init_map(pose.toSE3(), max_dist, timestamp);
}

std::vector<VoxelMap::Index> VoxelMap::get_voxels_in_range(const lgmath::se2::Transformation& pose, double max_dist) const {
    std::vector<Index> indices;
    const Eigen::Matrix<double, 3, 3> pose_mat = pose.matrix();
    const double x_center = pose_mat(0, 2);
    const double y_center = pose_mat(1, 2);
    const auto center = index(x_center, y_center);
    const int32_t n = static_cast<int32_t>(std::ceil(max_dist / res_));
    for (int32_t da = -n; da <= n; ++da) {
        for (int32_t db = -n; db <= n; ++db) {
            if (std::sqrt(std::pow(da * res_, 2) + std::pow(db * res_, 2)) > max_dist) {
                continue;
            }
            const Index idx{center.first + da, center.second + db};
            if (contains(idx)) {
                indices.push_back(idx);
            }
        }
    }
    return indices;
}

std::vector<VoxelMap::Index> VoxelMap::get_sorted_keys_downsampled(double downsample_factor) const {
    if (voxels_.empty()) return {};
    if (downsample_factor > 1.0 || downsample_factor <= 0.0) {
        throw std::invalid_argument("Downsample factor must be in (0, 1]");
    }

    std::vector<Index> keys;
    keys.reserve(voxels_.size());

    // Collect and sort all keys
    for (const auto& kv : voxels_) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());

    // No downsample
    if (downsample_factor >= 1.0) return keys;

    std::vector<Index> downsampled_keys;
    downsampled_keys.reserve(static_cast<std::size_t>(std::ceil(keys.size() * downsample_factor)));

    const std::size_t step = static_cast<std::size_t>(
        std::max<double>(1.0, std::round(1.0 / downsample_factor)));
    for (std::size_t i = 0; i < keys.size(); i += step) {
        downsampled_keys.push_back(keys[i]);
    }
    return downsampled_keys;
}

void VoxelMap::visualize(double downsample_factor) const {
    if (voxels_.empty()) return;

    // Find bounds of the indices
    int32_t min_x = std::numeric_limits<int32_t>::max();
    int32_t max_x = std::numeric_limits<int32_t>::min();
    int32_t min_y = std::numeric_limits<int32_t>::max();
    int32_t max_y = std::numeric_limits<int32_t>::min();

    for (const auto &[idx, val] : voxels_) {
        min_x = std::min(min_x, idx.first);
        max_x = std::max(max_x, idx.first);
        min_y = std::min(min_y, idx.second);
        max_y = std::max(max_y, idx.second);
    }

    int width  = max_x - min_x + 1;
    int height = max_y - min_y + 1;

    cv::Mat img(height, width, CV_64F, cv::Scalar(0)); // use double for intensity

    // Fill image
    for (const auto &[idx, val] : voxels_) {
        int x = idx.first - min_x;
        int y = idx.second - min_y;
        img.at<double>(y, x) = val; // row = y = u, col = x = v
    }

    // Normalize to 0-255 and convert to 8-bit for display
    cv::Mat img8;
    double minVal, maxVal;
    cv::minMaxLoc(img, &minVal, &maxVal);
    img.convertTo(img8, CV_8U, 255.0 / (maxVal - minVal), -minVal * 255.0 / (maxVal - minVal));

    // Show image
    cv::namedWindow("Scan", cv::WINDOW_NORMAL);
    cv::resizeWindow("Scan", 480, 480);
    cv::imshow("Scan", img);
    cv::waitKey(0);
    cv::destroyAllWindows();
}

void VoxelMap::save_to_file(const std::string& filepath) const {
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("Failed to open file for writing: " + filepath);
    }
    auto write = [&ofs](const auto& value) {
        ofs.write(reinterpret_cast<const char*>(&value), sizeof(value));
    };

    uint32_t seq_len = static_cast<uint32_t>(sequence_id_.size());
    write(seq_len);
    ofs.write(sequence_id_.data(), seq_len);

    write(res_);
    write(static_cast<uint32_t>(poses_.size()));
    write(static_cast<uint32_t>(voxels_.size()));

    for (size_t i = 0; i < poses_.size(); ++i) {
        write(pose_timestamps_[i]);
        write(static_cast<double>(poses_[i].r_ab_inb()(0)));
        write(static_cast<double>(poses_[i].r_ab_inb()(1)));
        write(static_cast<double>(poses_[i].vec()(2)));
    }

    for (const auto& kv : voxels_) {
        write(kv.first.first);
        write(kv.first.second);
        write(kv.second);
    }

    if (!ofs) {
        throw std::runtime_error("Failed to write voxel map: " + filepath);
    }
}

void VoxelMap::load_from_file(const std::string& filepath) {
    std::ifstream ifs(filepath, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open file for reading: " + filepath);
    }
    auto read = [&ifs, &filepath](auto& value) {
        if (!ifs.read(reinterpret_cast<char*>(&value), sizeof(value))) {
            throw std::runtime_error("Truncated voxel map file: " + filepath);
        }
    };

    uint32_t seq_len = 0;
    read(seq_len);
    sequence_id_.assign(seq_len, '\0');
    if (!ifs.read(sequence_id_.data(), seq_len)) {
        throw std::runtime_error("Truncated voxel map file: " + filepath);
    }

    uint32_t num_poses = 0;
    uint32_t num_voxels = 0;
    read(res_);
    read(num_poses);
    read(num_voxels);

    clear_pose_data();
    pose_timestamps_.reserve(num_poses);
    poses_.reserve(num_poses);
    for (uint32_t i = 0; i < num_poses; ++i) {
        int64_t timestamp;
        double x, y, yaw;
        read(timestamp);
        read(x);
        read(y);
        read(yaw);
        lgmath::so2::Rotation C(yaw);
        Eigen::Vector2d r;
        r << x, y;
        const Eigen::Matrix2d C_mat = C.matrix();
        const Eigen::Vector2d r_ba_ina = -C_mat.transpose() * r;
        pose_timestamps_.push_back(timestamp);
        poses_.emplace_back(C_mat, r_ba_ina);
    }

    voxels_.clear();
    voxels_.reserve(num_voxels);
    for (uint32_t i = 0; i < num_voxels; ++i) {
        int32_t x, y;
        double intensity;
        read(x);
        read(y);
        read(intensity);
        voxels_[{x, y}] = intensity;
    }
    std::cout << "Loaded voxel map of sequence '" << sequence_id_ << "' with " << num_poses
              << " poses and " << num_voxels << " voxels from: " << filepath << std::endl;
}

bool VoxelMap::contains(Index idx) const { return voxels_.find(idx) != voxels_.end(); }

double& VoxelMap::at(Index idx) { return voxels_.at(idx); }

const double& VoxelMap::at(Index idx) const { return voxels_.at(idx); }

}