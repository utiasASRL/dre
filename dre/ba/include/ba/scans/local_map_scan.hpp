// local_map_scan.hpp
#pragma once

#include <ba/scans/scan.hpp>
#include <Eigen/Dense>
#include <lgmath/se3/Transformation.hpp>
#include <opencv2/opencv.hpp>
#include <ba/utils/io_utils.hpp>
#include <opencv2/core/eigen.hpp>
#include <iostream>
#include <fstream>
#include <cstring>
#include <optional>
#include <cmath>

namespace ba {

class LocalMapScan : public Scan {
public:
    using PixelCoords = std::pair<double, double>;
    using Index = std::pair<int32_t, int32_t>;

    LocalMapScan(
        int64_t timestamp,
        int scan_id,
        double local_map_res,
        double max_range,
        const OptimizationOptions& opts,
        const lgmath::se3::Transformation& pose,
        const fs::path& img_path,
        std::optional<fs::path> cumul_img_path = std::nullopt)
        : Scan(timestamp, scan_id, opts.meas_std, pose),
        res_(local_map_res),
        max_range_(max_range),
        range_factor_(opts.range_factor),
        cumul_thresh_(opts.cumul_thresh),
        zero_thresh_(opts.zero_thresh),
        img_width_(0),
        img_height_(0),
        img_path_(img_path),
        cumul_img_path_(std::move(cumul_img_path)) {
        
        // Check that image file exists
        if (!fs::exists(img_path_)) {
            throw std::invalid_argument(
                "Local map image file does not exist: " + img_path_.string());
        }

        // Read dimensions from the PNG header (decoding the full image here
        // just for its size is too slow).
        std::tie(img_width_, img_height_) = read_png_dimensions(img_path_);

        // Keep only the centre that measurements within max_range can reach
        crop_x_ = crop_margin(img_width_);
        crop_y_ = crop_margin(img_height_);
        img_width_ -= 2 * crop_x_;
        img_height_ -= 2 * crop_y_;
    }

    // Read image dimensions from a PNG's IHDR chunk without decoding the image
    static std::pair<int, int> read_png_dimensions(const fs::path& path) {
        std::ifstream file(path, std::ios::binary);
        unsigned char header[24];
        if (!file.read(reinterpret_cast<char*>(header), sizeof(header))) {
            throw std::runtime_error("Failed to read PNG header: " + path.string());
        }
        static const unsigned char png_sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
        if (std::memcmp(header, png_sig, sizeof(png_sig)) != 0) {
            throw std::runtime_error("Not a PNG file: " + path.string());
        }
        auto be32 = [&header](int offset) {
            return static_cast<int>((header[offset] << 24) | (header[offset + 1] << 16) |
                                    (header[offset + 2] << 8) | header[offset + 3]);
        };
        // IHDR is always the first chunk: width at byte 16, height at byte 20
        return {be32(16), be32(20)};
    }

    // Add initializer that takes in Eigen matrix directly (mostly for testing)
    LocalMapScan(
        int64_t timestamp,
        int scan_id,
        double local_map_res,
        double max_range,
        const OptimizationOptions& opts,
        const lgmath::se3::Transformation& pose,
        const Eigen::MatrixXf& local_map)
        : Scan(timestamp, scan_id, opts.meas_std, pose),
        res_(local_map_res),
        max_range_(max_range),
        range_factor_(opts.range_factor),
        cumul_thresh_(opts.cumul_thresh),
        zero_thresh_(opts.zero_thresh),
        img_width_(local_map.cols()),
        img_height_(local_map.rows()),
        local_map_(local_map) {}

    // In-memory 8-bit local map, with an optional cumulative returns image of the same size
    LocalMapScan(
        int64_t timestamp,
        int scan_id,
        double local_map_res,
        double max_range,
        const OptimizationOptions& opts,
        const lgmath::se3::Transformation& pose,
        const cv::Mat& local_map_u8,
        const cv::Mat& cumul_u8 = cv::Mat())
        : Scan(timestamp, scan_id, opts.meas_std, pose),
        res_(local_map_res),
        max_range_(max_range),
        range_factor_(opts.range_factor),
        cumul_thresh_(opts.cumul_thresh),
        zero_thresh_(opts.zero_thresh),
        img_width_(local_map_u8.cols),
        img_height_(local_map_u8.rows) {
        if (local_map_u8.type() != CV_8UC1) {
            throw std::invalid_argument("Local map image must be 8-bit single channel");
        }
        crop_x_ = crop_margin(img_width_);
        crop_y_ = crop_margin(img_height_);
        img_width_ -= 2 * crop_x_;
        img_height_ -= 2 * crop_y_;
        const cv::Rect centre(crop_x_, crop_y_, img_width_, img_height_);
        cv::cv2eigen(local_map_u8(centre), local_map_u8_);
        if (!cumul_u8.empty()) {
            if (cumul_u8.size() != local_map_u8.size() || cumul_u8.type() != CV_8UC1) {
                throw std::invalid_argument("Cumulative returns image must match the local map");
            }
            cv::cv2eigen(cumul_u8(centre), cumul_u8_);
        }
    }

    // Gaussian blur, renormalized to [0, 1], of an 8-bit local map; returns an 8-bit image.
    // With adaptive_blur, sigma grows until min_percent_nonzero of the pixels exceed min_int_val_tol.
    static cv::Mat blur(const cv::Mat& img_u8, const FrameProcessingOptions& opts);

    std::optional<Measurement> interpolate(double x, double y) const override;
    bool check_coverage_at_point(double x, double y) const override;
    double res() const { return res_; }
    int img_width() const { return img_width_; }
    int img_height() const { return img_height_; }

    // Convert world frame coordinates to local image coordinates with origin at center of image
    PixelCoords coord_to_image_coord(double x, double y) const;

    // Convert world frame coordinates to root pixel index
    Index get_root_pixel_coords(double x, double y) const;

    // Convert world frame coordinates to pixel coordinates
    // Note that image coordinates have x up and y right, with (0,0) in the middle of the image
    // Pixel coordinates have u right and v down, with (0,0) at the top-left corner of the image
    PixelCoords coord_to_pixel(double x, double y, Eigen::Matrix<double, 2, 3> *jacobian = nullptr) const;

    // Clone method for deep copying
    std::shared_ptr<Scan> clone() const override {
        return std::make_shared<LocalMapScan>(*this);
    }

    // Load/unload heavy data
    void load_data() override;
    void unload_data() override {
        if (img_path_.empty()) {
            return;  // in-memory map, nothing to reload
        }
        local_map_u8_.resize(0, 0);
        cumul_u8_.resize(0, 0);
        local_map_.resize(0, 0);
        cumul_img_.resize(0, 0);
    }
    bool data_loaded() const override {
        return local_map_.size() != 0 || local_map_u8_.size() != 0;
    }
    std::size_t read_bytes() const override {
        return static_cast<std::size_t>(img_width_ + 2 * crop_x_) * (img_height_ + 2 * crop_y_);
    }
    std::size_t data_bytes() const override {
        if (img_path_.empty()) {
            return sizeof(float) * (local_map_.size() + cumul_img_.size()) +
                   local_map_u8_.size() + cumul_u8_.size();
        }
        const std::size_t pixels = static_cast<std::size_t>(img_width_) * img_height_;
        return pixels * (cumul_img_path_.has_value() ? 2 : 1);
    }

private:
    double res_;
    double max_range_;  // m, measurements beyond this are ignored
    double range_factor_;
    double cumul_thresh_;
    double zero_thresh_;
    int img_width_;
    int img_height_;
    using ImageU8 = Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic>;

    // Images read from file stay 8-bit; in-memory maps are float
    Eigen::MatrixXf local_map_;
    Eigen::MatrixXf cumul_img_;
    ImageU8 local_map_u8_;
    ImageU8 cumul_u8_;

    // Pixels to drop on each side of a dimension, keeping max_range plus an interpolation margin
    int crop_margin(int size) const {
        const double half = std::ceil(max_range_ / res_) + 2.0;
        const double margin = std::floor(0.5 * (size - 1) - half);
        return (std::isfinite(margin) && margin > 0.0) ? static_cast<int>(margin) : 0;
    }
    int crop_x_ = 0;
    int crop_y_ = 0;

    float local_map_at(int row, int col) const;
    float cumul_at(int row, int col) const;
    bool has_cumul() const { return cumul_img_.size() != 0 || cumul_u8_.size() != 0; }
    fs::path img_path_;
    std::optional<fs::path> cumul_img_path_;
};


}