#include <array>
#include <optional>
#include <ba/scans/local_map_scan.hpp>
#include <lgmath/se2/Operations.hpp>
#include <ba/utils/io_utils.hpp>

namespace ba {

namespace {
// 8-bit to [0, 1], computed by OpenCV so values match a float conversion exactly
const std::array<float, 256>& u8_to_float() {
    static const std::array<float, 256> lut = [] {
        cv::Mat in(1, 256, CV_8U);
        for (int i = 0; i < 256; ++i) in.at<uint8_t>(0, i) = static_cast<uint8_t>(i);
        cv::Mat out;
        in.convertTo(out, CV_32F, 1.0 / 255.0);
        std::array<float, 256> values;
        for (int i = 0; i < 256; ++i) values[i] = out.at<float>(0, i);
        return values;
    }();
    return lut;
}
}  // namespace

float LocalMapScan::local_map_at(int row, int col) const {
    return local_map_u8_.size() != 0 ? u8_to_float()[local_map_u8_(row, col)] : local_map_(row, col);
}

float LocalMapScan::cumul_at(int row, int col) const {
    return cumul_u8_.size() != 0 ? u8_to_float()[cumul_u8_(row, col)] : cumul_img_(row, col);
}

std::optional<Scan::Measurement> LocalMapScan::interpolate(double x, double y) const {
    if (!data_loaded()) {
        throw std::runtime_error("Local map data not loaded for scan ID: " + std::to_string(id()));
    }
    // Check coverage first
    if (!check_coverage_at_point(x, y)) {
        return std::nullopt;
    }
    // Get pixel coordinates and Jacobian
    Eigen::Matrix<double, 2, 3> d_g_d_T;
    PixelCoords p = coord_to_pixel(x, y, &d_g_d_T);
    double u = p.first;
    double v = p.second;

    // Get root pixel coords
    Index root_px = get_root_pixel_coords(x, y);
    int a = root_px.first;
    int b = root_px.second;

    // Check value of cumulative image at this point
    if (has_cumul()) {
        // Threshold
        double cumul_value = cumul_at(b, a);
        double root_intensity = local_map_at(b, a);
        if (cumul_value > cumul_thresh_) {
            return std::nullopt;
        }
        if (root_intensity < 0.1 && cumul_value > zero_thresh_) {
            return std::nullopt;
        }
    }

    // Get intensities at four corners
    double int_ab = local_map_at(b, a);
    double int_ab1 = local_map_at(b + 1, a);
    double int_a1b = local_map_at(b, a + 1);
    double int_a1b1 = local_map_at(b + 1, a + 1);

    // Get weights
    double u_tilde = u - static_cast<double>(a);
    double v_tilde = v - static_cast<double>(b);
    double w0 = (1.0 - u_tilde) * (1.0 - v_tilde);
    double w1 = (1.0 - u_tilde) * v_tilde;
    double w2 = u_tilde * (1.0 - v_tilde);
    double w3 = u_tilde * v_tilde;

    // Bilinear interpolation
    double int_xy = w0 * int_ab + w1 * int_ab1 + w2 * int_a1b + w3 * int_a1b1;

    // Compute Jacobian
    double d_B_d_u = (1.0 - v_tilde) * (int_a1b - int_ab) + v_tilde * (int_a1b1 - int_ab1);
    double d_B_d_v = (1.0 - u_tilde) * (int_ab1 - int_ab) + u_tilde * (int_a1b1 - int_a1b);
    Eigen::Matrix<double, 1, 2> d_B_d_g;
    d_B_d_g << d_B_d_u, d_B_d_v;
    Eigen::Matrix<double, 1, 3> jacobian = d_B_d_g * d_g_d_T;

    // Compute covariance
    double raw_meas_cov = meas_std_ * meas_std_;
    double covariance = (w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3) * raw_meas_cov;
    // Add range-dependent uncertainty
    PixelCoords img_coords = coord_to_image_coord(x, y);
    double range2 = std::pow(img_coords.first, 2) + std::pow(img_coords.second, 2);
    covariance += (range_factor_ * range_factor_) * range2;

    // Form measurement
    Measurement meas;
    meas.x = x;
    meas.y = y;
    meas.intensity = int_xy;
    meas.covariance = covariance;
    meas.jacobian = jacobian;

    return meas;
}

bool LocalMapScan::check_coverage_at_point(double x, double y) const {
    PixelCoords p = coord_to_image_coord(x, y);
    if (p.first * p.first + p.second * p.second > max_range_ * max_range_) {
        return false;
    }
    // Check if the four pixels surrounding (x, y) are within image bounds
    Index root_px = get_root_pixel_coords(x, y);
    int a = root_px.first;
    int b = root_px.second;
    return (a >= 0 && b >= 0 && a < (img_width_ - 1) && b < (img_height_ - 1));
}

LocalMapScan::PixelCoords LocalMapScan::coord_to_image_coord(double x, double y) const {
    Eigen::Matrix<double, 3, 3> pose2d_inv_mat = pose_.toSE2().inverse().matrix();
    Eigen::Matrix<double,  3, 1> p_hom = pose2d_inv_mat * Eigen::Vector3d(x, y, 1.0);
    return {p_hom(0), p_hom(1)};
}

LocalMapScan::PixelCoords LocalMapScan::coord_to_pixel(double x, double y, Eigen::Matrix<double, 2, 3> *jacobian) const {
    Eigen::Matrix<double, 2, 3> D;
    D << 0, 1/res_, 0,
         -1/res_, 0, 0;
    PixelCoords img_coords = coord_to_image_coord(x, y);
    Eigen::Matrix<double,  3, 1> p_hom = Eigen::Vector3d(img_coords.first, img_coords.second, 1.0);
    Eigen::Vector2d p = D * p_hom + 0.5 * Eigen::Vector2d(img_width_ - 1, img_height_ - 1);

    if (jacobian) {
        *jacobian = D * lgmath::se2::point2fs(p_hom.head<2>(), 1.0);
    }

    return {p(0), p(1)};
}

LocalMapScan::Index LocalMapScan::get_root_pixel_coords(double x, double y) const {
    PixelCoords p = coord_to_pixel(x, y);
    int px = static_cast<int>(std::floor(p.first));
    int py = static_cast<int>(std::floor(p.second));
    return {px, py};
}

cv::Mat LocalMapScan::blur(const cv::Mat& img_u8, const FrameProcessingOptions& opts) {
    cv::Mat img;
    img_u8.convertTo(img, CV_32F, 1.0 / 255.0);

    const double eps = opts.min_int_val_tol;
    cv::Mat blurred;
    double percent_nonzero = 0.0;
    double sigma = opts.adaptive_blur ? 3.0 : opts.gauss_blur_sigma;
    while (percent_nonzero < opts.min_percent_nonzero) {
        int ksize = (int(std::ceil(6 * sigma)) | 1);
        cv::GaussianBlur(img, blurred, cv::Size(ksize, ksize), sigma);

        double min_val, max_val;
        cv::minMaxLoc(blurred, &min_val, &max_val);
        blurred = (blurred - min_val) / (max_val - min_val);

        percent_nonzero = 100.0 * cv::countNonZero(blurred > eps) / (blurred.rows * blurred.cols);

        if (!opts.adaptive_blur || sigma > opts.max_blur_sigma) {
            break;
        }
        sigma += 2.0;
    }

    cv::threshold(blurred, blurred, 0.0, 0.0, cv::THRESH_TOZERO);
    cv::threshold(blurred, blurred, 1.0, 1.0, cv::THRESH_TRUNC);

    cv::Mat out;
    blurred.convertTo(out, CV_8U, 255.0);
    return out;
}

void LocalMapScan::load_data() {
    auto read = [](const fs::path& path) {
        cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
        if (img.empty()) {
            throw std::runtime_error("Failed to read image: " + path.string());
        }
        return img;
    };
    const cv::Rect centre(crop_x_, crop_y_, img_width_, img_height_);
    cv::cv2eigen(read(img_path_)(centre), local_map_u8_);
    if (cumul_img_path_.has_value()) {
        cv::cv2eigen(read(cumul_img_path_.value())(centre), cumul_u8_);
    }
}

} // namespace ba