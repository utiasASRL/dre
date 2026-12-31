#include "ba/utils/io_utils.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

namespace ba {

void load_poses_and_times(const std::filesystem::path &file, std::vector<lgmath::se3::Transformation> &all_poses, std::vector<double> &all_times) {
    std::ifstream ifs(file, std::ios::in);
    if (!ifs) {
        throw std::runtime_error("Failed to open trajectory file: " + file.string());
    }
    std::string line;
    while (std::getline(ifs, line)) {
        std::stringstream ss(line);
        double t, x, y, theta;
        if (!(ss >> t >> x >> y >> theta)) {
            continue;
        }

        Eigen::Matrix4d T_ab_mat = Eigen::Matrix4d::Identity();
        T_ab_mat.block<3, 1>(0, 3) << x, y, 0.0;
        T_ab_mat.block<2, 2>(0, 0) << cos(theta), -sin(theta),
                                      sin(theta),  cos(theta);
        all_poses.push_back(lgmath::se3::Transformation(T_ab_mat));
        all_times.push_back(t / 1e6);  // convert to seconds
    }
    if (all_poses.empty()) {
        throw std::runtime_error("No poses found in trajectory file: " + file.string());
    }
}

std::filesystem::path pogo_traj_file(const std::filesystem::path &seq_path) {
    return seq_path / "pose_graph_traj.txt";
}

std::filesystem::path dro_traj_file(const std::filesystem::path &seq_path) {
    return seq_path / "odometry_2d" / (seq_path.filename().string() + ".txt");
}

void load_unbiased_odometry(const std::filesystem::path &seq_path, std::vector<lgmath::se3::Transformation> &all_poses, std::vector<double> &all_times) {
    load_poses_and_times(dro_traj_file(seq_path), all_poses, all_times);

    // Median of the bias of the pairs of scans ("t_i t_j bias(rad/s)" rows)
    std::ifstream ifs(seq_path / "gyro_bias.txt");
    std::vector<double> biases;
    double t_i, t_j, value;
    while (ifs >> t_i >> t_j >> value) {
        biases.push_back(value);
    }
    if (biases.empty()) {
        std::cout << "No gyro bias from PoGO (no gyro_bias.txt): using DRO's odometry as it is" << std::endl;
        return;
    }
    std::sort(biases.begin(), biases.end());
    const double bias = 0.5 * (biases[(biases.size() - 1) / 2] + biases[biases.size() / 2]);
    std::cout << "Gyro bias removed from DRO's odometry: " << bias * 180.0 / M_PI << " deg/s" << std::endl;

    // Chain the scan-to-scan motions, with the bias removed from their rotations
    Eigen::Matrix4d T_prev = all_poses.front().matrix();
    Eigen::Matrix4d T_new = T_prev;
    for (size_t i = 1; i < all_poses.size(); ++i) {
        const Eigen::Matrix4d T_cur = all_poses[i].matrix();
        Eigen::Matrix4d T_rel = T_prev.inverse() * T_cur;
        const double theta = std::atan2(T_rel(1, 0), T_rel(0, 0)) - bias * (all_times[i] - all_times[i - 1]);
        T_rel.block<2, 2>(0, 0) << cos(theta), -sin(theta),
                                   sin(theta),  cos(theta);
        T_new = T_new * T_rel;
        all_poses[i] = lgmath::se3::Transformation(T_new);
        T_prev = T_cur;
    }
}

double load_local_map_res(const std::filesystem::path &seq_path) {
    const std::filesystem::path file = seq_path / "dro_config.yaml";
    if (!std::filesystem::exists(file)) {
        throw std::runtime_error("Missing " + file.string() + ": rerun DRO to save it with the local maps");
    }
    const YAML::Node config = YAML::LoadFile(file.string());
    if (!config["direct"] || !config["direct"]["local_map_res"]) {
        throw std::runtime_error("No direct.local_map_res in " + file.string());
    }
    return config["direct"]["local_map_res"].as<double>();
}

lgmath::se3::Transformation get_interpolated_pose(
    const std::vector<lgmath::se3::Transformation> &all_poses,
    const std::vector<double> &all_times,
    double query_time) {
    const size_t N = all_times.size();
    // Handle exceptions
    if (N == 0) throw std::runtime_error("Empty pose/time vectors");
    if (query_time < all_times.front()) throw std::runtime_error("Query time (" + std::to_string(query_time) + ") before first timestamp (" + std::to_string(all_times.front()) + ")");
    if (query_time > all_times.back()) throw std::runtime_error("Query time (" + std::to_string(query_time) + ") after last timestamp (" + std::to_string(all_times.back()) + ")");

    // Sort for nearest idx
    auto it = std::lower_bound(all_times.begin(), all_times.end(), query_time);
    size_t idx = std::distance(all_times.begin(), it);

    // Handle idx exceptions right on boundary
    if (idx == 0) return all_poses.front();
    if (idx >= N) return all_poses.back();

    // We already handled boundaries, so idx >= 1 here
    size_t i = idx - 1;
    // Compute interpolation alpha
    double t0 = all_times[i];
    double t1 = all_times[i + 1];
    double alpha = (query_time - t0) / (t1 - t0);

    Eigen::Matrix4d T_0 = all_poses[i].matrix();
    Eigen::Matrix4d T_1 = all_poses[i + 1].matrix();

    // Interpolate the translation linearly
    Eigen::Vector3d t0_vec = T_0.block<3, 1>(0, 3);
    Eigen::Vector3d t1_vec = T_1.block<3, 1>(0, 3);
    Eigen::Vector3d t_interp = (1.0 - alpha) * t0_vec + alpha * t1_vec;

    // Interpolate the rotation using slerp
    Eigen::Matrix3d R0 = T_0.block<3, 3>(0, 0);
    Eigen::Matrix3d R1 = T_1.block<3, 3>(0, 0);
    Eigen::Quaterniond q0(R0);
    Eigen::Quaterniond q1(R1);
    Eigen::Quaterniond q_interp = q0.slerp(alpha, q1);
    Eigen::Matrix3d R_interp = q_interp.toRotationMatrix();

    // Construct the interpolated transformation
    Eigen::Matrix4d T_interp = Eigen::Matrix4d::Identity();
    T_interp.block<3, 3>(0, 0) = R_interp;
    T_interp.block<3, 1>(0, 3) = t_interp;

    return lgmath::se3::Transformation(T_interp);
}


void save_img_bin(const std::filesystem::path &filepath, const cv::Mat& img) {
    std::ofstream ofs(filepath, std::ios::binary);
    int32_t rows = img.rows;
    int32_t cols = img.cols;
    ofs.write((char*)&rows, sizeof(rows));
    ofs.write((char*)&cols, sizeof(cols));
    ofs.write((char*)img.ptr<float>(), rows * cols * sizeof(float));
}

cv::Mat load_img_bin(const std::filesystem::path &filepath) {
    std::ifstream ifs(filepath, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open image file: " + filepath.string());
    }
    
    int32_t rows, cols;
    ifs.read((char*)&rows, sizeof(rows));
    ifs.read((char*)&cols, sizeof(cols));
    
    if (!ifs.good()) {
        throw std::runtime_error("Failed to read image dimensions from file: " + filepath.string());
    }
    
    if (rows <= 0 || cols <= 0) {
        throw std::runtime_error("Invalid image dimensions from file " + filepath.string() + 
                                ": rows=" + std::to_string(rows) + ", cols=" + std::to_string(cols));
    }
    
    // Check for unreasonably large dimensions (e.g., > 100,000 pixels in any dimension)
    if (rows > 100000 || cols > 100000) {
        throw std::runtime_error("Image dimensions suspiciously large from file " + filepath.string() + 
                                ": rows=" + std::to_string(rows) + ", cols=" + std::to_string(cols) + 
                                ". This may indicate file corruption.");
    }
    
    cv::Mat img(rows, cols, CV_32F);
    ifs.read((char*)img.ptr<float>(), rows * cols * sizeof(float));
    
    if (!ifs.good()) {
        throw std::runtime_error("Failed to read image data from file: " + filepath.string());
    }
    
    return img;
}

} // namespace ba