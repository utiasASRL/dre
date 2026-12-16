// loader.hpp
#pragma once

#include <string>
#include <memory>
#include <ba/scans/scan.hpp>
#include <ba/scans/local_map_scan.hpp>
#include <ankerl/unordered_dense.h>
#include <chrono>
#include <exception>
#include <iostream>
#include <queue>

namespace ba {

class ScanManager {
public:
    ScanManager(int max_loaded_scans = 0) {
        if (max_loaded_scans >= 1) {
            max_loaded_scans_ = static_cast<size_t>(max_loaded_scans);
        } else {
            // Set equal to max int to effectively disable limit
            max_loaded_scans_ = std::numeric_limits<size_t>::max();
        }
    }

    std::size_t max_loaded_scans() const { return max_loaded_scans_; }

    void set_max_loaded_scans(int max_loaded_scans) {
        if (max_loaded_scans >= 1) {
            max_loaded_scans_ = static_cast<size_t>(max_loaded_scans);
        } else {
            throw std::invalid_argument("max_loaded_scans must be >= 1");
        }
    }

    void add_scan(std::shared_ptr<Scan> scan) {
        id_to_idx_[scan->id()] = num_scans();
        idx_to_id_.push_back(scan->id());
        scans_.emplace(scan->id(), scan);
    }

    std::shared_ptr<Scan> get_scan(int scan_id) {
        return scans_.at(scan_id);
    }

    std::shared_ptr<const Scan> get_scan(int scan_id) const {
        return scans_.at(scan_id);
    }

    bool has_scan(int scan_id) const {
        return scans_.find(scan_id) != scans_.end();
    }

    int num_scans() const {
        return static_cast<int>(scans_.size());
    }

    int queue_size() const {
        return static_cast<int>(loaded_scan_queue_.size());
    }

    void set_ref_timestamp(int64_t timestamp) {
        ref_timestamp_ = timestamp;
    }

    int64_t ref_timestamp() const {
        return ref_timestamp_;
    }

    int num_active_scans() const {
        int count = 0;
        for (const auto& kv : scans_) {
            if (!kv.second->is_fixed()) {
                count++;
            }
        }
        return count;
    }

    void load_data(std::vector<int> scan_ids = {}) {
        std::vector<int> load_scan_ids;
        if (scan_ids.empty()) {
            load_scan_ids = idx_to_id_;
        } else {
            load_scan_ids = scan_ids;
        }
        // Ensure we do not exceed max_loaded_scans_
        if (load_scan_ids.size() > max_loaded_scans_) {
            throw std::runtime_error("ScanManager: Trying to load " + std::to_string(load_scan_ids.size()) + 
                                        " scans with max_loaded_scans set to " + std::to_string(max_loaded_scans_));
        }

        // Make room for the missing scans, then read them in parallel
        std::vector<std::shared_ptr<Scan>> to_load;
        for (int scan_id : load_scan_ids) {
            auto scan = scans_.at(scan_id);
            if (scan->data_loaded()) {
                continue; // already loaded
            }
            if (loaded_scan_queue_.size() >= max_loaded_scans_) {
                // Find scan thats not in the current load list
                while (!loaded_scan_queue_.empty()) {
                    int unload_scan_id = loaded_scan_queue_.front();
                    // Check if this scan is in the current load list
                    if (std::find(load_scan_ids.begin(), load_scan_ids.end(), unload_scan_id) == load_scan_ids.end()) {
                        // Not in load list, unload it
                        loaded_scan_queue_.pop();
                        scans_.at(unload_scan_id)->unload_data();
                        break;
                    } else {
                        // In load list, move to back of queue
                        loaded_scan_queue_.pop();
                        loaded_scan_queue_.push(unload_scan_id);
                    }
                }
            }
            to_load.push_back(scan);
            loaded_scan_queue_.push(scan_id);
        }

        const auto start = std::chrono::steady_clock::now();
        std::exception_ptr error;
        #pragma omp parallel for schedule(dynamic)
        for (std::size_t i = 0; i < to_load.size(); ++i) {
            try {
                to_load[i]->load_data();
            } catch (...) {
                #pragma omp critical
                if (!error) error = std::current_exception();
            }
        }
        if (error) std::rethrow_exception(error);
        load_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        num_loads_ += to_load.size();
    }

    // Time spent reading scans, and how many were read
    double load_seconds() const { return load_seconds_; }
    std::size_t num_loads() const { return num_loads_; }

    void unload_all_data() {
        while (!loaded_scan_queue_.empty()) {
            int scan_id = loaded_scan_queue_.front();
            loaded_scan_queue_.pop();
            scans_.at(scan_id)->unload_data();
        }
    }

    std::vector<int> get_all_scan_ids() const {
        return idx_to_id_;
    }

    int idx_to_id(int scan_idx) const {
        return idx_to_id_.at(scan_idx);
    }

    int id_to_idx(int scan_id) const {
        return id_to_idx_.at(scan_id);
    }

    void apply_noise_to_scans(double pos_stddev, double yaw_stddev) {
        for (const auto& kv : scans_) {
            kv.second->apply_noise_to_pose(pos_stddev, yaw_stddev);
        }
    }

    ScanManager deep_copy() const {
        ScanManager copy;
        for (const auto& scan_id : idx_to_id_) {
            const auto& scan = scans_.at(scan_id);
            auto scan_clone = scan->clone();
            copy.add_scan(scan_clone);
        }
        return copy;
    }

private:
    ankerl::unordered_dense::map<int, std::shared_ptr<Scan>> scans_;
    std::vector<int> idx_to_id_;                  // scan_idx -> scan_id
    std::unordered_map<int, std::size_t> id_to_idx_; // scan_id -> scan_idx
    std::queue<int> loaded_scan_queue_;
    size_t max_loaded_scans_ = 0; // 0 means no limit
    int64_t ref_timestamp_ = 0; // The timestamp of the first scan in the sequence, even if its not added
    double load_seconds_ = 0.0;
    std::size_t num_loads_ = 0;
};


} // namespace ba