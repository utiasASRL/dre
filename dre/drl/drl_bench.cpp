// Localizes recorded local maps frame by frame, each seeded from the previous estimate moved by the odometry,
// and logs the trajectory and per-stage timings.
//
// Usage: drl_bench <config_loc.yaml> <frames_dir> <out_dir> [num_threads]
// frames_dir holds info.csv (idx,t_us,x,y,theta,res), init.txt (x y yaw), img_<idx>.png, cumul_<idx>.png.

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <lgmath/so2/Rotation.hpp>

#include "drl_core.hpp"

namespace fs = std::filesystem;

namespace {
lgmath::se2::Transformation make_pose(double x, double y, double theta) {
    lgmath::so2::Rotation C(theta);
    Eigen::Vector2d r(x, y);
    return lgmath::se2::Transformation(C.matrix(), -C.matrix().transpose() * r);
}

struct FrameInfo {
    int idx;
    int64_t t_us;
    double x, y, theta, res;
};
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: drl_bench <config_loc.yaml> <frames_dir> <out_dir> [num_threads]\n";
        return 1;
    }
    const YAML::Node config = YAML::LoadFile(argv[1]);
    const fs::path frames_dir = argv[2];
    const fs::path out_dir = argv[3];
    int num_threads = config["num_threads"].as<int>();
    if (argc > 4) num_threads = std::stoi(argv[4]);
    int init_blur_frames = 0;
    double init_blur_scale = 1.0;
    if (config["init_blur"]) {
        init_blur_frames = config["init_blur"]["frames"].as<int>(0);
        init_blur_scale = config["init_blur"]["scale"].as<double>(1.0);
    }
    const auto proc = ba::load_frame_processing_options(config["frame_processing"]);
    auto opt = ba::load_optimization_options(config["optimization"]);
    if (!opt.use_cumul_thresh) {
        opt.cumul_thresh = std::numeric_limits<double>::infinity();
        opt.zero_thresh = std::numeric_limits<double>::infinity();
    }
    cv::setNumThreads(num_threads);

    ba::VoxelMap map(1.0);
    map.load_from_file(config["map_path"].as<std::string>());
    const drl::Localizer localizer(map, proc, opt, num_threads, drl::SpeedOptions::load(config["speed"]));

    std::vector<FrameInfo> frames;
    {
        std::ifstream f(frames_dir / "info.csv");
        std::string line;
        std::getline(f, line);
        while (std::getline(f, line)) {
            std::replace(line.begin(), line.end(), ',', ' ');
            std::istringstream ss(line);
            FrameInfo fi;
            ss >> fi.idx >> fi.t_us >> fi.x >> fi.y >> fi.theta >> fi.res;
            frames.push_back(fi);
        }
    }
    double ix, iy, iyaw;
    std::ifstream(frames_dir / "init.txt") >> ix >> iy >> iyaw;
    const auto initial_pose = make_pose(ix, iy, iyaw);

    fs::create_directories(out_dir);
    std::ofstream traj(out_dir / "drl_traj.txt");
    std::ofstream stats(out_dir / "drl_stats.csv");
    stats << "t_us,iterations,cost,num_voxels,total_ms,blur_ms,scan_ms,voxels_ms,solve_ms\n";

    lgmath::se2::Transformation prev_loc, prev_dro;
    bool has_prev = false;
    double sum[5] = {0, 0, 0, 0, 0};
    double sum_iters = 0;
    for (size_t k = 0; k < frames.size(); ++k) {
        const auto& fi = frames[k];
        char name[64];
        std::snprintf(name, sizeof(name), "img_%06d.png", fi.idx);
        const cv::Mat img = cv::imread((frames_dir / name).string(), cv::IMREAD_GRAYSCALE);
        std::snprintf(name, sizeof(name), "cumul_%06d.png", fi.idx);
        cv::Mat cumul;
        if (opt.use_cumul_thresh && fs::exists(frames_dir / name)) {
            cumul = cv::imread((frames_dir / name).string(), cv::IMREAD_GRAYSCALE);
        }
        const auto dro_pose = make_pose(fi.x, fi.y, fi.theta);
        const auto init_pose = has_prev ? prev_loc * (prev_dro.inverse() * dro_pose) : initial_pose * dro_pose;
        const double blur_scale = static_cast<int>(k) < init_blur_frames ? init_blur_scale : 1.0;
        const auto r = localizer.localize(img, cumul, fi.res, init_pose, fi.t_us, static_cast<int>(k), blur_scale);
        prev_loc = r.pose;
        prev_dro = dro_pose;
        has_prev = true;

        traj << fi.t_us << " " << std::setprecision(10) << r.pose.r_ab_inb()(0) << " " << r.pose.r_ab_inb()(1) << " "
             << r.pose.vec()(2) << "\n";
        stats << fi.t_us << "," << r.iterations << "," << std::setprecision(8) << r.cost << "," << r.num_voxels << ","
              << r.times.total << "," << r.times.blur << "," << r.times.scan << "," << r.times.voxels << ","
              << r.times.solve << "\n";
        sum[0] += r.times.total;
        sum[1] += r.times.blur;
        sum[2] += r.times.scan;
        sum[3] += r.times.voxels;
        sum[4] += r.times.solve;
        sum_iters += r.iterations;
    }
    const double n = static_cast<double>(frames.size());
    std::cout << std::fixed << std::setprecision(2) << "frames " << frames.size() << " threads " << num_threads
              << " | mean ms: total " << sum[0] / n << " blur " << sum[1] / n << " scan " << sum[2] / n << " voxels "
              << sum[3] / n << " solve " << sum[4] / n << " | iters " << sum_iters / n << "\n";
    return 0;
}
