// ba_problem.hpp
#pragma once

#include <ba/problem/problem.hpp>

namespace ba {

class BAProblem : public Problem {
public:
    explicit BAProblem(Options& opts) : Problem(opts) {}

    void validate_opts() override;
    void init_seq_id() override;
    void get_scan_indeces() override;
    void init_scans();
    void init_map();
    void init_scans_and_map() override {
        init_scans();
        init_map();
    }
    void finalize() override;

private:
    // Trajectory file the scan poses are initialized from
    fs::path init_poses_file() const;
};

}   // namespace ba