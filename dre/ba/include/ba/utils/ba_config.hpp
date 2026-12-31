// ba_config.hpp
#pragma once

#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>
#include <filesystem>

namespace fs = std::filesystem;

namespace ba {

struct OptimizationOptions {
    int max_iterations = 20;
    double convergence_tol = 1e-3;
    double alpha = 0.5;        // step size
    int max_cost_increases = 3; // max number of consecutive iterations with cost increase before stopping
    double meas_std = 1.0;       // intensity units
    bool use_pose_prior = false;  // tie consecutive keyframes with DRO's odometry, without the gyro bias found by PoGO
    double rel_pose_prior_translation_std = 0.1; // meters
    double rel_pose_prior_rotation_std = 5.0;    // degrees
    double range_factor = 0.0;   // factor to scale range uncertainty to intensity uncertainty
    bool use_cumul_thresh = true;
    double cumul_thresh = 1.0;   // threshold to ignore measurements with too high a cumulative return
    double zero_thresh = 1.0;    // max cumul return threshold to consider a measurement as zero return
    double max_memory_gb = 0.0;  // RAM for keyframe images and the solve (<=0: 80% of available)
};

struct FrameProcessingOptions {
    double local_map_res = 0.1;  // m/pixel, read from the sequence's dro_config.yaml
    double max_dist = 80.0; // meters
    double gauss_blur_sigma = 3.0; // pixels
    bool adaptive_blur = true; // adaptively choose Gaussian blur sigma based on scan content
    double max_blur_sigma = 15.0; // max sigma to use for adaptive blur
    double min_int_val_tol = 0.5; // intensity units
    double min_percent_nonzero = 0.3; // percent
};

struct BAOptions {
    double voxel_res = 1.0;        // meters
    std::string seq_id;
    std::string init_poses = "pogo";  // 'pogo', 'dro' or 'file'
    fs::path init_poses_file;         // trajectory file ("t_us x y theta" rows) used when init_poses is 'file'
    std::vector<std::pair<int, int>> frame_ranges = {{0, -1}}; // pairs of (start_frame, end_frame) to consider for mapping, -1 for end_frame means last frame

    // Keyframing
    double max_kf_dist = 2.0;    // meters
    double max_kf_rot = 10.0;    // degrees

    // Frame processing
    FrameProcessingOptions frame_processing_opts;

    // BA optimization
    OptimizationOptions optimization_opts;
};

struct Options {
    int num_threads = 1;

    // Folder holding one subfolder of DRO/PoGO outputs per sequence
    fs::path meas_path;

    // Output parameters
    fs::path output_path;

    // BA parameters
    BAOptions ba_opts;
};

OptimizationOptions load_optimization_options(const YAML::Node& config);
FrameProcessingOptions load_frame_processing_options(const YAML::Node& config);
BAOptions load_ba_options(const YAML::Node& config);

// Relative paths in the config are resolved against base_dir
Options load_options(const YAML::Node& config, const fs::path& base_dir = {});

} // namespace ba
