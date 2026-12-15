#include <ba/problem/ba_problem.hpp>
#include <ba/utils/io_utils.hpp>
#include <random>
#include <opencv2/opencv.hpp>
#include <ba/scans/local_map_scan.hpp>

namespace ba {

void BAProblem::validate_opts() {
    // Check that BA opts exist
    if (opts_.ba_opts.seq_id.empty()) {
        throw std::invalid_argument("BAProblem: seq_id must be specified in BA options");
    }
}

void BAProblem::init_seq_id() {
    seq_id_ = opts_.ba_opts.seq_id;
}

fs::path BAProblem::init_poses_file() const {
    const std::string& source = opts_.ba_opts.init_poses;
    const fs::path seq_path = opts_.meas_path / seq_id_;
    if (source == "pogo") return ba::pogo_traj_file(seq_path);
    if (source == "dro") return ba::dro_traj_file(seq_path);
    if (source == "file") {
        if (opts_.ba_opts.init_poses_file.empty()) {
            throw std::invalid_argument("init_poses is 'file' but init_poses_file is not set");
        }
        return opts_.ba_opts.init_poses_file;
    }
    throw std::invalid_argument("Invalid init_poses option: " + source + " (expected 'pogo', 'dro' or 'file')");
}

void BAProblem::get_scan_indeces() {
    std::cout << "Selecting scan indices based on frame ranges..." << std::endl;

    // Load the trajectory the scan poses are initialized from
    const fs::path init_file = init_poses_file();
    std::cout << "Initial poses from: " << init_file.string() << std::endl;
    std::vector<lgmath::se3::Transformation> all_init_poses;
    std::vector<double> all_init_times;
    ba::load_poses_and_times(init_file, all_init_poses, all_init_times);
    int num_outside_traj = 0;
    bool anchor_set = false;

    // Initialize looping through trajectory
    lgmath::se3::Transformation T_est_abs_0(Eigen::Matrix4d(Eigen::Matrix4d::Identity()));
    lgmath::se3::Transformation T_kf_prev(Eigen::Matrix4d(Eigen::Matrix4d::Identity()));  // Previous keyframe pose
    int kf_prev_id = 0;

    // Loop through all images
    // TODO: This is already done in preload_images, refactor to avoid duplicate work
    fs::path all_img_dir = opts_.meas_path / seq_id_ / opts_.ba_opts.frame_processing_opts.input_type;
    // Sort files in directory
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(all_img_dir)) {
        if (entry.path().extension() != ".png") {
            continue;
        }
        if (entry.is_regular_file()) {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());

    // Check validity of frame ranges
    int num_scans = files.size();
    int max_frame = 0;
    std::vector<std::pair<int, int>> frame_ranges = opts_.ba_opts.frame_ranges;
    for (auto& range : frame_ranges) {
        if (range.second == -1) {
            range.second = num_scans - 1;
        }
        if (range.second < range.first) {
            throw std::invalid_argument("Invalid frame range: [" + std::to_string(range.first) + ", " + std::to_string(range.second) + "]");
        }
        if (range.first < 0 || range.second >= num_scans) {
            throw std::out_of_range("Frame range out of bounds: [" + std::to_string(range.first) + ", " + std::to_string(range.second) + "]");
        }
        max_frame = std::max(max_frame, range.second);
    }

    std::cout << "Ranges are:" << std::endl;
    for (const auto& range : frame_ranges) {
        std::cout << "[" << range.first << ", " << range.second << "]" << std::endl;
    }

    int num_checked = -1;
    int num_loaded = 0;
    for (const auto& path : files) {
        // Only consider files ending with .png
        if (path.extension() != ".png") {
            continue;
        }
        num_checked++;

        // Check if frame in desired ranges
        bool in_range = false;
        for (const auto& range : frame_ranges) {
            if (num_checked >= range.first && num_checked <= range.second) {
                in_range = true;
                break;
            }
        }

        // Load in scan pose
        int64_t timestamp = std::stoll(path.stem().string()); // in microseconds
        double timestamp_seconds = timestamp / 1e6; // convert to seconds

        // Scans outside the time span of the initial trajectory have no initial pose
        if (timestamp_seconds < all_init_times.front() || timestamp_seconds > all_init_times.back()) {
            num_outside_traj++;
            continue;
        }
        lgmath::se3::Transformation T_est_abs = ba::get_interpolated_pose(all_init_poses, all_init_times, timestamp_seconds);

        if (num_loaded != 0) {
            // Temp, only load scans close to frame 0 in translation
            // double translation_from_0 = (T_est_abs.r_ab_inb() - T_est_abs_0.r_ab_inb()).norm();
            // if (translation_from_0 > 5.0) {
            //     continue;
            // }
        
            // Check if this pose is a keyframe
            lgmath::se3::Transformation T_kf_rel = T_est_abs.inverse() * T_kf_prev;
            double del_x = T_kf_rel.r_ab_inb()(0);
            double del_y = T_kf_rel.r_ab_inb()(1);
            double del_theta = T_kf_rel.vec()(5); // Yaw angle
            double translation_mag = std::sqrt(std::pow(del_x, 2) + std::pow(del_y, 2));
            double rotation_mag = std::abs(del_theta) * 180.0 / M_PI; // convert to degrees
            if (translation_mag < opts_.ba_opts.max_kf_dist && rotation_mag < opts_.ba_opts.max_kf_rot) {
                // Not a keyframe, skip
                continue;
            }
            // Set up prior from prev keyframe radar frame to this keyframe radar frame
            pose_priors_[{kf_prev_id, num_checked}] = T_kf_rel;
        }
        // Always want to root map in first pose, whether we use it or not
        if (!anchor_set) {
            T_est_0_abs_ = T_est_abs;
            anchor_set = true;
        }

        // We've decided this is a keyframe!
        kf_prev_id = num_checked;
        T_kf_prev = T_est_abs;

        if (!in_range) {
            // We want to do keyframing in the same way for all frames, but dont
            // want to load out of range
            continue;
        }

        // Add to list of scan indices to load
        scan_indices_.push_back(num_checked);
        T_est_abs_list_.push_back(T_est_abs);

        num_loaded++;
    }

    if (num_outside_traj > 0) {
        std::cout << "Skipped " << num_outside_traj << " scans outside the initial trajectory's time span." << std::endl;
    }

    // Sort scan indices
    std::sort(scan_indices_.begin(), scan_indices_.end());
}

void BAProblem::init_scans() {
    std::cout << "Loading scans..." << std::endl;

    // Initialize uniform distribution for noise
    std::uniform_real_distribution<double> translation_dist(-opts_.ba_opts.init_translation_std, opts_.ba_opts.init_translation_std);
    double rotation_std_rad = opts_.ba_opts.init_rotation_std * M_PI / 180.0;
    std::uniform_real_distribution<double> rotation_dist(-rotation_std_rad, rotation_std_rad);
    std::mt19937 rng(opts_.seed >= 0 ? opts_.seed : std::random_device{}());

    for (size_t i=0; i < scan_indices_.size(); i++) {
        int idx = scan_indices_[i];

        // Load in estimated pose
        lgmath::se3::Transformation T_est_rel = T_est_0_abs_.inverse() * T_est_abs_list_[i];
        T_est_rel = T_est_rel.toSE2().toSE3();

        // Load in image paths
        const auto& img_path = img_paths_[i];
        std::optional<fs::path> cumul_img_path = std::nullopt;
        if (opts_.ba_opts.optimization_opts.use_cumul_thresh) {
            if (cumul_paths_.empty()) {
                throw std::runtime_error("Cumulative image paths are empty but use_cumul_thresh is true.");
            }
            cumul_img_path = cumul_paths_[i];
        }

        // Add noise to initial pose estimate if specified
        if (i != 0 && (opts_.ba_opts.init_translation_std > 0.0 || opts_.ba_opts.init_rotation_std > 0.0)) {
            // Add noise sampled from a uniform distribution
            Eigen::Vector3d noise;
            noise << translation_dist(rng), translation_dist(rng), rotation_dist(rng);
            lgmath::se3::Transformation T_noise = lgmath::se2::Transformation(noise).toSE3();
            T_est_rel = T_est_rel * T_noise;
        }

        auto scan = std::make_shared<ba::LocalMapScan>(timestamps_[i],
                                                        idx,
                                                        opts_.ba_opts.frame_processing_opts.local_map_res,
                                                        opts_.ba_opts.optimization_opts,
                                                        T_est_rel,
                                                        img_path,
                                                        cumul_img_path);
        if (opts_.ba_opts.fix_first_scan && i == 0) {
            scan->set_fixed(true); // Fix the first scan's pose
        }
        scan_manager_.add_scan(scan);
    }

    std::cout << "Loaded " << scan_manager_.num_scans() << " scans." << std::endl;
}

void BAProblem::init_map() {
    // Create voxel_map
    voxel_map_ = VoxelMap(opts_.ba_opts.voxel_res);
    voxel_map_.set_sequence_id(seq_id_);
    // Initialize voxel map around all scans
    std::cout << "Initializing voxel map..." << std::endl;
    for (int scan_id : scan_manager_.get_all_scan_ids()) {
        auto scan = scan_manager_.get_scan(scan_id);
        voxel_map_.init_map(scan->pose(), opts_.ba_opts.frame_processing_opts.max_dist, scan->timestamp());
    }

    std::pair<double, double> x_bounds = voxel_map_.x_bounds();
    std::pair<double, double> y_bounds = voxel_map_.y_bounds();

    std::cout << "Map bounds:" << std::endl;
    std::cout << "X: [" << x_bounds.first << ", " << x_bounds.second << "] meters" << std::endl;
    std::cout << "Y: [" << y_bounds.first << ", " << y_bounds.second << "] meters" << std::endl;
    std::cout << "Initialized voxel map with " << voxel_map_.size() << " voxels." << std::endl;
}

void BAProblem::finalize() {
    // Save results
    if (opts_.save_result)
        result_.save_full_result();

    // Visualize results
    if (opts_.save_result && opts_.visualize_result)
        result_.visualize();
}

}   // namespace ba