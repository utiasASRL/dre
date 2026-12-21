#pragma once

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <list>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>
#include <lgmath/se2/Transformation.hpp>
#include <lgmath/so2/Rotation.hpp>
#include <opencv2/opencv.hpp>

// Teach-run vertices and submaps for DRTR, as written by DRO's submap table (drtr/ folder).
// Each submap is the local map of its vertex, blurred and sampled at the centres of a
// regular grid (as VTR's direct radar pipeline stores it); localization uses the submap of
// the trunk vertex, the teach vertex closest to the current pose.
namespace drtr {

// Map pose (x, y, theta) of a scan as T_map_scan
inline lgmath::se2::Transformation make_pose(double x, double y, double theta) {
    lgmath::so2::Rotation C(theta);
    Eigen::Vector2d r(x, y);
    return lgmath::se2::Transformation(C.matrix(), -C.matrix().transpose() * r);
}

struct Vertex {
    int64_t t_us;
    lgmath::se2::Transformation pose;
    int submap;
};

struct Submap {
    int64_t t_us;
    lgmath::se2::Transformation pose;
    std::string png;  // absolute path of the local map image
};

// Submap voxels (centres and intensities) in the frame of the submap's scan
struct Voxels {
    std::vector<double> x, y, i;
};

struct SubmapOptions {
    double map_resolution = 1.0;  // m, voxel size
    double blur_sigma = 3.0;      // pixels, Gaussian blur of the local map
    double local_map_res = 0.1;   // m / pixel of the local map images
    int search_depth = 10;        // vertices searched ahead of the trunk
    int search_back_depth = 0;    // vertices searched behind the trunk
    double angle_weight = 7.0;    // m / rad, weight of the rotation in the vertex distance
    size_t cache_size = 8;        // submaps kept in memory
};

class SubmapStore {
public:
    SubmapStore(const std::string& dir, const SubmapOptions& opts) : opts_(opts) {
        namespace fs = std::filesystem;
        const fs::path table_dir(dir);
        const fs::path seq_dir = fs::absolute(table_dir).lexically_normal().parent_path();
        {
            std::ifstream f(table_dir / "submaps.txt");
            if (!f) throw std::runtime_error("Cannot open " + (table_dir / "submaps.txt").string());
            std::string line;
            while (std::getline(f, line)) {
                std::istringstream ss(line);
                int id;
                int64_t t;
                double x, y, th;
                std::string png;
                if (!(ss >> id >> t >> x >> y >> th >> png)) continue;
                if (id != static_cast<int>(submaps_.size())) throw std::runtime_error("Submap ids are not consecutive");
                submaps_.push_back({t, make_pose(x, y, th), (seq_dir / png).string()});
            }
        }
        {
            std::ifstream f(table_dir / "vertices.txt");
            if (!f) throw std::runtime_error("Cannot open " + (table_dir / "vertices.txt").string());
            std::string line;
            while (std::getline(f, line)) {
                std::istringstream ss(line);
                int64_t t;
                double x, y, th;
                int submap;
                if (!(ss >> t >> x >> y >> th >> submap)) continue;
                if (submap < 0 || submap >= static_cast<int>(submaps_.size())) {
                    throw std::runtime_error("Vertex refers to a missing submap");
                }
                vertices_.push_back({t, make_pose(x, y, th), submap});
            }
        }
        if (vertices_.empty()) throw std::runtime_error("No vertices in " + dir);
    }

    const std::vector<Vertex>& vertices() const { return vertices_; }
    const std::vector<Submap>& submaps() const { return submaps_; }
    size_t trunk() const { return trunk_; }

    // Moves the trunk to the vertex closest to the pose (T_map_scan) within the search window,
    // by translation plus angle_weight times rotation of their relative pose
    size_t update_trunk(const lgmath::se2::Transformation& pose) {
        const size_t begin = trunk_ > static_cast<size_t>(opts_.search_back_depth)
                                 ? trunk_ - static_cast<size_t>(opts_.search_back_depth) : 0;
        const size_t end = std::min(vertices_.size(), trunk_ + static_cast<size_t>(opts_.search_depth) + 1);
        double best = std::numeric_limits<double>::infinity();
        size_t best_id = trunk_;
        for (size_t k = begin; k < end; ++k) {
            const Eigen::Vector3d xi = (pose.inverse() * vertices_[k].pose).vec();
            const double d = xi.head<2>().norm() + opts_.angle_weight * std::abs(xi(2));
            if (d < best) {
                best = d;
                best_id = k;
            }
        }
        trunk_ = best_id;
        return trunk_;
    }

    // Voxels of a submap in its scan frame (built on first use, a few kept in memory)
    std::shared_ptr<const Voxels> voxels(int id) {
        const auto it = cache_.find(id);
        if (it != cache_.end()) {
            lru_.remove(id);
            lru_.push_front(id);
            return it->second;
        }
        auto vox = std::make_shared<const Voxels>(build(submaps_[id].png));
        cache_[id] = vox;
        lru_.push_front(id);
        while (lru_.size() > opts_.cache_size) {
            cache_.erase(lru_.back());
            lru_.pop_back();
        }
        return vox;
    }

private:
    // Blurred local map, scaled to [0, 1] and quantized to 8 bits, sampled bilinearly at the
    // voxel centres over the whole image
    Voxels build(const std::string& png) const {
        const cv::Mat raw = cv::imread(png, cv::IMREAD_GRAYSCALE);
        if (raw.empty()) throw std::runtime_error("Cannot read " + png);
        cv::Mat img;
        raw.convertTo(img, CV_32F);
        const int ksize = static_cast<int>(std::ceil(6.0 * opts_.blur_sigma)) | 1;
        cv::GaussianBlur(img, img, cv::Size(ksize, ksize), opts_.blur_sigma);
        double mn, mx;
        cv::minMaxLoc(img, &mn, &mx);
        img = (img - mn) / std::max(mx - mn, 1e-9);
        cv::threshold(img, img, 0.0, 0.0, cv::THRESH_TOZERO);
        cv::threshold(img, img, 1.0, 1.0, cv::THRESH_TRUNC);
        cv::Mat q;
        img.convertTo(q, CV_8U, 255.0);
        q.convertTo(img, CV_32F, 1.0 / 255.0);

        const double res = opts_.local_map_res;
        const double vres = opts_.map_resolution;
        const int W = img.cols, H = img.rows;
        const double cu = 0.5 * (W - 1), cv_ = 0.5 * (H - 1);
        const int nx = static_cast<int>(std::ceil((H - 1) * res / 2.0 / vres));
        const int ny = static_cast<int>(std::ceil((W - 1) * res / 2.0 / vres));
        Voxels out;
        for (int ix = -nx; ix <= nx; ++ix) {
            for (int iy = -ny; iy <= ny; ++iy) {
                const double x = (ix + 0.5) * vres;
                const double y = (iy + 0.5) * vres;
                const double u = y / res + cu;
                const double v = -x / res + cv_;
                const int a = static_cast<int>(std::floor(u));
                const int b = static_cast<int>(std::floor(v));
                if (a < 0 || b < 0 || a >= W - 1 || b >= H - 1) continue;
                const double ut = u - a, vt = v - b;
                const double inten = (1 - ut) * (1 - vt) * img.at<float>(b, a) + (1 - ut) * vt * img.at<float>(b + 1, a) +
                                     ut * (1 - vt) * img.at<float>(b, a + 1) + ut * vt * img.at<float>(b + 1, a + 1);
                out.x.push_back(x);
                out.y.push_back(y);
                out.i.push_back(inten);
            }
        }
        return out;
    }

    SubmapOptions opts_;
    std::vector<Vertex> vertices_;
    std::vector<Submap> submaps_;
    size_t trunk_ = 0;
    std::unordered_map<int, std::shared_ptr<const Voxels>> cache_;
    std::list<int> lru_;
};

}  // namespace drtr
