#include "ba/utils/ba_config.hpp"
#include <stdexcept>

namespace ba {

OptimizationOptions load_optimization_options(const YAML::Node& config) {
    OptimizationOptions opts;

    if (config["max_iterations"])
        opts.max_iterations = config["max_iterations"].as<int>();
    if (config["convergence_tol"])
        opts.convergence_tol = config["convergence_tol"].as<double>();
    if (config["alpha"])
        opts.alpha = config["alpha"].as<double>();
    if (config["max_cost_increases"])
        opts.max_cost_increases = config["max_cost_increases"].as<int>();
    if (config["meas_std"])
        opts.meas_std = config["meas_std"].as<double>();
    if (config["rel_pose_prior"]) {
        const YAML::Node& prior = config["rel_pose_prior"];
        if (prior["use_pose_prior"])
            opts.use_pose_prior = prior["use_pose_prior"].as<bool>();
        if (prior["translation_std"])
            opts.rel_pose_prior_translation_std = prior["translation_std"].as<double>();
        if (prior["rotation_std"])
            opts.rel_pose_prior_rotation_std = prior["rotation_std"].as<double>();
    }

    if (config["range_factor"])
        opts.range_factor = config["range_factor"].as<double>();
    if (config["use_cumul_thresh"])
        opts.use_cumul_thresh = config["use_cumul_thresh"].as<bool>();
    if (config["cumul_thresh"])
        opts.cumul_thresh = config["cumul_thresh"].as<double>();
    if (config["zero_thresh"])
        opts.zero_thresh = config["zero_thresh"].as<double>();
    if (config["num_coarse_iterations"])
        opts.num_coarse_iterations = config["num_coarse_iterations"].as<int>();
    if (config["coarse_downsample"])
        opts.coarse_downsample = config["coarse_downsample"].as<double>();
    if (config["refine_downsample"])
        opts.refine_downsample = config["refine_downsample"].as<double>();
    if (config["tile_size"])
        opts.tile_size = config["tile_size"].as<double>();
    if (config["max_loaded_scans"])
        opts.max_loaded_scans = config["max_loaded_scans"].as<int>();

    return opts;
}

FrameProcessingOptions load_frame_processing_options(const YAML::Node& config) {
    FrameProcessingOptions opts;

    if (config["input_type"])
        opts.input_type = config["input_type"].as<std::string>();
    if (config["local_map_res"])
        opts.local_map_res = config["local_map_res"].as<double>();
    if (config["max_dist"])
        opts.max_dist = config["max_dist"].as<double>();
    if (config["gauss_blur_sigma"])
        opts.gauss_blur_sigma = config["gauss_blur_sigma"].as<double>();
    if (config["adaptive_blur"])
        opts.adaptive_blur = config["adaptive_blur"].as<bool>();
    if (config["max_blur_sigma"])
        opts.max_blur_sigma = config["max_blur_sigma"].as<double>();
    if (config["min_int_val_tol"])
        opts.min_int_val_tol = config["min_int_val_tol"].as<double>();
    if (config["min_percent_nonzero"])
        opts.min_percent_nonzero = config["min_percent_nonzero"].as<double>();

    return opts;
}

BAOptions load_ba_options(const YAML::Node& config) {
    BAOptions opts;

    if (config["voxel_res"])
        opts.voxel_res = config["voxel_res"].as<double>();
    if (config["seq_id"])
        opts.seq_id = config["seq_id"].as<std::string>();
    if (config["save_H"])
        opts.save_H = config["save_H"].as<bool>();
    if (config["init_poses"])
        opts.init_poses = config["init_poses"].as<std::string>();
    if (config["init_poses_file"])
        opts.init_poses_file = fs::path(config["init_poses_file"].as<std::string>());
    if (config["init_translation_std"])
        opts.init_translation_std = config["init_translation_std"].as<double>();
    if (config["init_rotation_std"])
        opts.init_rotation_std = config["init_rotation_std"].as<double>();
    if (config["frame_ranges"]) {
        opts.frame_ranges.clear();
        for (const auto& range_node : config["frame_ranges"]) {
            if (range_node.IsSequence() && range_node.size() == 2) {
                int start_frame = range_node[0].as<int>();
                int end_frame = range_node[1].as<int>();
                opts.frame_ranges.emplace_back(start_frame, end_frame);
            } else {
                throw std::runtime_error("Invalid frame range format in config file.");
            }
        }
    }
    // Keyframing
    if (config["keyframing"]) {
        if (config["keyframing"]["max_kf_dist"])
            opts.max_kf_dist = config["keyframing"]["max_kf_dist"].as<double>();
        if (config["keyframing"]["max_kf_rot"])
            opts.max_kf_rot = config["keyframing"]["max_kf_rot"].as<double>();
        if (config["keyframing"]["fix_first_scan"])
            opts.fix_first_scan = config["keyframing"]["fix_first_scan"].as<bool>();
    }
    // Frame processing
    if (config["frame_processing"]) {
        opts.frame_processing_opts = load_frame_processing_options(config["frame_processing"]);
    }
    // BA optimization
    if (config["optimization"]) {
        opts.optimization_opts = load_optimization_options(config["optimization"]);
    }

    return opts;
}

namespace {

fs::path resolve(const fs::path& path, const fs::path& base_dir) {
    if (path.empty() || path.is_absolute() || base_dir.empty()) return path;
    return (base_dir / path).lexically_normal();
}

}  // namespace

Options load_options(const YAML::Node& config, const fs::path& base_dir) {
    Options opts;

    if (config["num_threads"])
        opts.num_threads = config["num_threads"].as<int>();
    if (config["seed"])
        opts.seed = config["seed"].as<int>();

    if (config["data"] && config["data"]["meas_path"]) {
        opts.meas_path = resolve(config["data"]["meas_path"].as<std::string>(), base_dir);
    } else {
        throw std::runtime_error("Config file missing required 'data.meas_path' field");
    }

    if (config["output"]) {
        if (config["output"]["save_result"])
            opts.save_result = config["output"]["save_result"].as<bool>();
        if (config["output"]["output_path"])
            opts.output_path = resolve(config["output"]["output_path"].as<std::string>(), base_dir);
        if (config["output"]["visualize"])
            opts.visualize_result = config["output"]["visualize"].as<bool>();
    }

    if (config["ba"]) {
        opts.ba_opts = load_ba_options(config["ba"]);
        opts.ba_opts.init_poses_file = resolve(opts.ba_opts.init_poses_file, base_dir);
    }

    return opts;
}

} // namespace ba
