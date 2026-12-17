#pragma once

#include <ba/scans/manager.hpp>
#include <ba/map/voxel_map.hpp>
#include <filesystem>

namespace fs = std::filesystem;

namespace ba {

// One evaluation of the cost: whether its poses were kept and the step taken from them
struct CostEvaluation {
    double cost;
    bool accepted;
    double alpha;       // NaN if no step followed
    double step_norm;   // NaN if no step followed
};

class Result {
public:
    Result(VoxelMap &voxel_map, ScanManager &scan_manager, const fs::path& output_dir)
        : voxel_map_(voxel_map),
          scan_manager_(scan_manager),
          output_dir_(output_dir) {
    }

    // Immutable accessors
    const std::vector<CostEvaluation>& cost_history() const { return cost_history_; }
    const std::string output_dir() const { return output_dir_.string(); }

    // Mutable accessors
    VoxelMap& voxel_map() { return voxel_map_; }
    ScanManager& scan_manager() { return scan_manager_; }

    // Adding info
    void add_cost(double cost, bool accepted, double alpha, double step_norm) {
        cost_history_.push_back({cost, accepted, alpha, step_norm});
    }

    // Result output, written to the output directory unless a file path is given
    void save_cost_history(const fs::path& file = {}) const;
    // One "t_us x y theta" row per scan, space separated
    void save_poses(const fs::path& file = {}) const;
    void save_voxel_map(const fs::path& file = {}) const;
    void save_full_result() const {
        save_cost_history();
        save_poses();
        save_voxel_map();
    }

    // Plot the saved voxel map and cost history to voxel_map.png and cost_history.png
    void visualize() const;

private:
    VoxelMap& voxel_map_;
    ScanManager& scan_manager_;
    const fs::path& output_dir_;

    std::vector<CostEvaluation> cost_history_;
};

} // namespace ba
