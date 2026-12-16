// Offline Dr-BA: jointly optimizes the keyframe poses and the voxel map of one
// sequence from the local maps and trajectories saved by DRO and PoGO.
//
// Usage: dr_ba [config.yaml] [sequence_id]
//   config.yaml  defaults to the installed config/ba/ba_config.yaml
//   sequence_id  overrides seq_id from the config
//
// Results go to <output_path>/<sequence_id>/: voxel_map.bin, ba_traj.txt,
// cost_history.csv and a copy of the config.

#include <ba/problem/ba_problem.hpp>
#include <ba/solver/ba_solver.hpp>
#include <ba/utils/ba_config.hpp>
#include <ba/utils/io_utils.hpp>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <Eigen/Core>
#include <omp.h>
#include <malloc.h>

#include <chrono>
#include <filesystem>
#include <iostream>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    // Give large buffers back to the system when freed, so reloading keyframes stays within max_memory_gb
    mallopt(M_MMAP_THRESHOLD, 1 << 20);
    try {
        fs::path config_path;
        if (argc > 1) {
            config_path = fs::path(argv[1]);
        } else {
            config_path = fs::path(ament_index_cpp::get_package_share_directory("dre")) / "config" / "ba" / "ba_config.yaml";
        }
        if (!fs::exists(config_path)) {
            throw std::runtime_error("Config file not found: " + config_path.string());
        }
        // Resolve symlinks so relative paths in the config are taken from where it really lives
        config_path = fs::canonical(config_path);
        std::cout << "Using config file: " << config_path.string() << std::endl;

        YAML::Node config = YAML::LoadFile(config_path.string());
        ba::Options opts = ba::load_options(config, config_path.parent_path());
        if (argc > 2) {
            opts.ba_opts.seq_id = argv[2];
        }
        if (opts.ba_opts.seq_id.empty()) {
            throw std::runtime_error("No sequence given: set seq_id in the config or pass it as the second argument");
        }
        opts.ba_opts.frame_processing_opts.local_map_res =
            ba::load_local_map_res(opts.meas_path / opts.ba_opts.seq_id);
        std::cout << "Local map resolution: " << opts.ba_opts.frame_processing_opts.local_map_res << " m/px" << std::endl;

        omp_set_num_threads(opts.num_threads);
        Eigen::setNbThreads(1);

        auto start_time = std::chrono::high_resolution_clock::now();

        opts.output_path /= opts.ba_opts.seq_id;
        fs::create_directories(opts.output_path);
        fs::copy_file(config_path, opts.output_path / "ba_config.yaml", fs::copy_options::overwrite_existing);
        std::cout << "Outputting results to: " << opts.output_path << std::endl;

        ba::BAProblem problem(opts);
        ba::DrBASolver solver(problem);
        solver.optimize();

        auto end_time = std::chrono::high_resolution_clock::now();
        std::cout << "Total optimization time: "
                  << std::chrono::duration<double>(end_time - start_time).count() << " s" << std::endl;

        problem.finalize();

        std::cout << "Results saved to: " << opts.output_path << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "dr_ba: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
