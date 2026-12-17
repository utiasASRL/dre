#include <ba/problem/problem.hpp>
#include <ba/scans/local_map_scan.hpp>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <sstream>
#include <iomanip>

namespace ba {

void Problem::preload_images() {
    if (scan_indices_.empty()) {
        throw std::runtime_error("Scan indices are empty. Cannot preload images.");
    }
    std::cout << "Preloading images for sequence: " << seq_id_ << std::endl;

    const FrameProcessingOptions& proc_opts = opts_.ba_opts.frame_processing_opts;
    const bool use_cumul_thresh = opts_.ba_opts.optimization_opts.use_cumul_thresh;

    // Set up temporary folder for Gaussian-blurred images to be stored
    fs::path temp_dir = opts_.meas_path / seq_id_ / "blurred";
    fs::create_directories(temp_dir);

    // Load in images
    fs::path all_img_dir = opts_.meas_path / seq_id_ / "local_maps";
    // Sort files in directory
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(all_img_dir)) {
        if (entry.path().extension() != ".png") {
            continue;
        }
        if (entry.is_regular_file()) {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());

    // Load in cumulative return images
    std::vector<fs::path> cumul_files;
    if (use_cumul_thresh) {
        fs::path cumul_img_dir = opts_.meas_path / seq_id_ / "cumulated_returns";
        for (const auto& entry : fs::directory_iterator(cumul_img_dir)) {
            if (entry.is_regular_file()) {
                cumul_files.push_back(entry.path());
            }
        }
        std::sort(cumul_files.begin(), cumul_files.end());
    }

    // Set reference timestamp based on first scan time
    int64_t ref_timestamp = std::stoll(files[0].stem().string());
    scan_manager_.set_ref_timestamp(ref_timestamp);

    // Loop through all images
    double min_percent_nonzero = proc_opts.min_percent_nonzero;

    // Create temporary scan path
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << min_percent_nonzero;
    std::string s_min_percent_nonzero = oss.str(); // "1.50"
    std::replace(s_min_percent_nonzero.begin(), s_min_percent_nonzero.end(), '.', '_'); // "1_50"
    oss.str("");
    oss << std::fixed << std::setprecision(2) << proc_opts.min_int_val_tol;
    std::string s_min_int_val_tol = oss.str(); // "0.05"
    std::replace(s_min_int_val_tol.begin(), s_min_int_val_tol.end(), '.', '_'); // "0_05"
    oss.str("");
    oss << std::fixed << std::setprecision(2) << proc_opts.max_blur_sigma;
    std::string s_max_blur_sigma = oss.str(); // "15.00"
    std::replace(s_max_blur_sigma.begin(), s_max_blur_sigma.end(), '.', '_'); // "15_00"

    fs::path temp_img_dir = temp_dir / "local_maps";
    fs::path temp_folder;
    if (!proc_opts.adaptive_blur) {
        temp_folder = std::to_string(static_cast<int>(std::round(proc_opts.gauss_blur_sigma)));
    } else {
        temp_folder = s_min_percent_nonzero + "pct_" + s_min_int_val_tol + "minint" + s_max_blur_sigma + "maxsigma";
    }
    temp_img_dir /= temp_folder;
    fs::create_directories(temp_img_dir);

    for (int idx : scan_indices_) {
        const auto& img_path = files[idx];
        std::string img_stem = img_path.stem().string(); // stem is just timestamp

        // Add timestamp to list
        int64_t timestamp = std::stoll(img_stem); // in microseconds
        timestamps_.push_back(timestamp);

        std::string image_name = img_stem;
        image_name += ".png";
        fs::path temp_img_path = temp_img_dir / image_name;

        // Load in image as Eigen matrix
        if (!fs::exists(temp_img_path)) {
            // Only process if the temp image does not already exist
            cv::Mat img = cv::imread(img_path.string(), cv::IMREAD_GRAYSCALE);
            if (img.empty()) {
                throw std::runtime_error("Failed to load image: " + img_path.string());
            }
            // Save blurred image to temp directory for easy loading
            cv::imwrite(temp_img_path, LocalMapScan::blur(img, proc_opts));
        }

        // Store path
        img_paths_.push_back(temp_img_path);
        if (use_cumul_thresh)
            cumul_paths_.push_back(cumul_files[idx]);

    }
    std::cout << "Preloaded " << img_paths_.size() << " images out of " << files.size() << " total images." << std::endl;
}





}   // namespace ba