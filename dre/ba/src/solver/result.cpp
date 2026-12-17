#include <ba/solver/result.hpp>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <lgmath/se2/Transformation.hpp>
#include <cmath>
#include <cstdlib>
#include <utility>

namespace ba {

void Result::save_cost_history(const fs::path& file) const {
    std::ofstream ofs(file.empty() ? output_dir_ / "cost_history.csv" : file);
    ofs << "evaluation,cost,accepted,alpha,step_norm\n" << std::setprecision(10);
    for (std::size_t i = 0; i < cost_history_.size(); ++i) {
        const CostEvaluation& e = cost_history_[i];
        ofs << i << "," << e.cost << "," << e.accepted << ",";
        if (!std::isnan(e.alpha)) ofs << e.alpha;
        ofs << ",";
        if (!std::isnan(e.step_norm)) ofs << e.step_norm;
        ofs << "\n";
    }
}

void Result::save_poses(const fs::path& file) const {
    std::ofstream ofs(file.empty() ? output_dir_ / "ba_traj.txt" : file);
    ofs << std::setprecision(10);
    for (int scan_id : scan_manager_.get_all_scan_ids()) {
        auto scan = scan_manager_.get_scan(scan_id);
        lgmath::se2::Transformation T_est = scan->pose2d();
        Eigen::Vector2d t_est = T_est.r_ab_inb();
        ofs << scan->timestamp() << " " << t_est(0) << " " << t_est(1) << " " << T_est.vec()(2) << "\n";
    }
}

void Result::save_voxel_map(const fs::path& file) const {
    voxel_map_.save_to_file((file.empty() ? output_dir_ / "voxel_map.bin" : file).string());
}

void Result::visualize() const {
    const std::pair<const char*, const char*> plots[] = {
        {"voxel_map.bin", DR_BA_SCRIPT_DIR "/plot_voxel_map.py"},
        {"cost_history.csv", DR_BA_SCRIPT_DIR "/plot_cost_history.py"},
    };
    for (const auto& [input, script] : plots) {
        if (output_dir_.empty() || !fs::exists(output_dir_ / input)) {
            std::cout << "No saved " << input << " to visualize." << std::endl;
            continue;
        }
        const std::string cmd = std::string("python3 ") + script + " " + output_dir_.string();
        if (std::system(cmd.c_str()) != 0) {
            std::cerr << "Visualization failed: " << cmd << std::endl;
        }
    }
}

}   // namespace ba
