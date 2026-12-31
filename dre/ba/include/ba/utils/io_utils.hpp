// io_utils.hpp
#pragma once

#include <filesystem>
#include <vector>
#include <lgmath/se3/Transformation.hpp>
#include <Eigen/Dense>
#include <opencv2/core.hpp>

namespace ba {

    // Load a planar trajectory file with "t_us x y theta" rows (space separated).
    // Lines that do not start with a number (e.g. a header) are skipped. Time in seconds.
    void load_poses_and_times(const std::filesystem::path &file, std::vector<lgmath::se3::Transformation> &all_poses, std::vector<double> &all_times);

    // PoGO trajectory of a sequence output folder (pose_graph_traj.txt)
    std::filesystem::path pogo_traj_file(const std::filesystem::path &seq_path);

    // DRO trajectory at the local map timestamps of a sequence output folder (odometry_2d/<seq>.txt)
    std::filesystem::path dro_traj_file(const std::filesystem::path &seq_path);

    // DRO trajectory without the gyro bias estimated by PoGO (gyro_bias.txt, only written after a loop
    // closure; without it, the trajectory is DRO's)
    void load_unbiased_odometry(const std::filesystem::path &seq_path, std::vector<lgmath::se3::Transformation> &all_poses, std::vector<double> &all_times);

    // Resolution (m/px) of the local maps, from the dro_config.yaml DRO saved in a sequence output folder
    double load_local_map_res(const std::filesystem::path &seq_path);

    // Get interpolated pose at query time using linear interpolation for translation and SLERP for rotation
    lgmath::se3::Transformation get_interpolated_pose(
        const std::vector<lgmath::se3::Transformation> &all_poses,
        const std::vector<double> &all_times,
        double query_time);

    // Handle local maps
    void save_img_bin(const std::filesystem::path &filepath, const cv::Mat &img);
    cv::Mat load_img_bin(const std::filesystem::path &filepath);

}