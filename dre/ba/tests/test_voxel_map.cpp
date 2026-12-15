#include <gtest/gtest.h>
#include <ba/map/voxel_map.hpp>
#include <iostream>
#include <filesystem>
#include <lgmath/se2/Transformation.hpp>

TEST(VoxelMapTests, ValidateObjectCreation) {
    double resolution = 0.5;
    ba::VoxelMap voxel_map(resolution);
    EXPECT_DOUBLE_EQ(voxel_map.res(), resolution);
    EXPECT_EQ(voxel_map.size(), 0);
}

TEST(VoxelMapTests, ValidateAddAndAccessVoxels) {
    ba::VoxelMap voxel_map(1.0);
    voxel_map.add_single_voxel(0, 0, 1.5);
    voxel_map.add_single_voxel(1.0, 1.0, 2.5); // Should map to (1,1)

    EXPECT_EQ(voxel_map.size(), 2);
    EXPECT_DOUBLE_EQ(voxel_map.at({0, 0}), 1.5);
    EXPECT_DOUBLE_EQ(voxel_map.at({1, 1}), 2.5);
}

TEST(VoxelMapTests, ValidateIndexConversion) {
    ba::VoxelMap voxel_map(0.5);
    auto idx1 = voxel_map.index(1.0, 1.0);
    EXPECT_EQ(idx1.first, 2);
    EXPECT_EQ(idx1.second, 2);

    auto idx2 = voxel_map.index(-0.1, -0.1);
    EXPECT_EQ(idx2.first, -1);
    EXPECT_EQ(idx2.second, -1);
}

TEST(VoxelMapTests, ValidateInitMap) {
    ba::VoxelMap voxel_map(1.0);
    lgmath::se2::Transformation pose(Eigen::Vector3d(0.0, 0.0, 0.0));
    double max_dist = 2.0;
    voxel_map.init_map(pose, max_dist, 0);

    // Expect voxels to be initialized in a square window around (0,0) within max_dist
    int expected_voxel_count = 0;
    for (int32_t a = -2; a <= 2; ++a) {
        for (int32_t b = -2; b <= 2; ++b) {
            if (std::sqrt(a * a + b * b) <= max_dist) {
                expected_voxel_count++;
                EXPECT_TRUE(voxel_map.contains({a, b}));
                EXPECT_DOUBLE_EQ(voxel_map.at({a, b}), 0.0);
            }
        }
    }
    EXPECT_EQ(voxel_map.size(), expected_voxel_count);
}

TEST(VoxelMapTests, ValidateZeroOutAndRandomize) {
    ba::VoxelMap voxel_map(1.0);
    voxel_map.add_single_voxel(0, 0, 1.0);
    voxel_map.add_single_voxel(1, 1, 2.0);

    voxel_map.zero_out();
    EXPECT_DOUBLE_EQ(voxel_map.at({0, 0}), 0.0);
    EXPECT_DOUBLE_EQ(voxel_map.at({1, 1}), 0.0);

    voxel_map.randomize(42); // Fixed seed for deterministic test
    EXPECT_GE(voxel_map.at({0, 0}), 0.0);
    EXPECT_LE(voxel_map.at({0, 0}), 1.0);
    EXPECT_GE(voxel_map.at({1, 1}), 0.0);
    EXPECT_LE(voxel_map.at({1, 1}), 1.0);
}

TEST(VoxelMapTests, ValidateContains) {
    ba::VoxelMap voxel_map(1.0);
    voxel_map.add_single_voxel(0, 0, 1.0);

    EXPECT_TRUE(voxel_map.contains({0, 0}));
    EXPECT_FALSE(voxel_map.contains({1, 1}));
}

TEST(VoxelMapTests, ValidateAtThrows) {
    ba::VoxelMap voxel_map(1.0);
    voxel_map.add_single_voxel(0, 0, 1.0);

    EXPECT_NO_THROW(voxel_map.at({0, 0}));
    EXPECT_THROW(voxel_map.at({1, 1}), std::out_of_range);
}

TEST(VoxelMapTests, ValidateAddSingleVoxelDoesNotOverwrite) {
    ba::VoxelMap voxel_map(1.0);
    voxel_map.add_single_voxel(0, 0, 1.0);
    voxel_map.add_single_voxel(0, 0, 2.0); // Should not overwrite

    EXPECT_DOUBLE_EQ(voxel_map.at({0, 0}), 1.0);
}

TEST(VoxelMapTests, ValidateVoxelSorting) {
    ba::VoxelMap voxel_map(1.0);
    voxel_map.add_single_voxel(2, 2, 1.0);
    voxel_map.add_single_voxel(0, 0, 1.0);
    voxel_map.add_single_voxel(1, 1, 1.0);

    auto sorted_keys = voxel_map.get_sorted_keys_downsampled(1.0);
    ASSERT_EQ(sorted_keys.size(), 3);
    EXPECT_EQ(sorted_keys[0], (ba::VoxelMap::Index{0, 0}));
    EXPECT_EQ(sorted_keys[1], (ba::VoxelMap::Index{1, 1}));
    EXPECT_EQ(sorted_keys[2], (ba::VoxelMap::Index{2, 2}));
}

TEST(VoxelMapTests, ValidateVoxelSortingWithDownsampling) {
    ba::VoxelMap voxel_map(1.0);
    voxel_map.add_single_voxel(2, 2, 1.0);
    voxel_map.add_single_voxel(0, 0, 1.0);
    voxel_map.add_single_voxel(1, 1, 1.0);
    voxel_map.add_single_voxel(3, 3, 1.0);

    auto downsampled_keys = voxel_map.get_sorted_keys_downsampled(1.0);
    ASSERT_EQ(downsampled_keys.size(), 4);
    downsampled_keys = voxel_map.get_sorted_keys_downsampled(0.5);
    ASSERT_EQ(downsampled_keys.size(), 2);
    downsampled_keys = voxel_map.get_sorted_keys_downsampled(0.25);
    ASSERT_EQ(downsampled_keys.size(), 1);
}
TEST(VoxelMapTests, ValidateSaveLoadRoundTrip) {
    ba::VoxelMap voxel_map(0.5);
    voxel_map.set_sequence_id("boreas-2024-12-03-12-54");
    voxel_map.add_single_voxel(-3, 7, 0.25);
    voxel_map.add_single_voxel(4, -1, 0.75);
    std::vector<int64_t> timestamps = {1733248462204684, 1733248474443103};
    std::vector<lgmath::se2::Transformation> poses = {
        lgmath::se2::Transformation(Eigen::Vector3d(0.0, 0.0, 0.0)),
        lgmath::se2::Transformation(Eigen::Vector3d(4.5, -1.25, 0.3))};
    voxel_map.set_poses(timestamps, poses);

    const std::string path = (std::filesystem::temp_directory_path() / "ba_test_voxel_map.bin").string();
    voxel_map.save_to_file(path);
    ba::VoxelMap loaded(path);
    std::filesystem::remove(path);

    EXPECT_EQ(loaded.sequence_id(), "boreas-2024-12-03-12-54");
    EXPECT_DOUBLE_EQ(loaded.res(), 0.5);
    ASSERT_EQ(loaded.size(), 2);
    EXPECT_DOUBLE_EQ(loaded.at({-3, 7}), 0.25);
    EXPECT_DOUBLE_EQ(loaded.at({4, -1}), 0.75);
    ASSERT_EQ(loaded.pose_timestamps(), timestamps);
    ASSERT_EQ(loaded.poses().size(), 2);
    for (size_t i = 0; i < poses.size(); ++i) {
        EXPECT_TRUE(loaded.poses()[i].matrix().isApprox(poses[i].matrix(), 1e-12));
    }
}

TEST(VoxelMapTests, ValidateSetPosesSizeMismatch) {
    ba::VoxelMap voxel_map(1.0);
    std::vector<lgmath::se2::Transformation> poses(2);
    EXPECT_THROW(voxel_map.set_poses({1}, poses), std::invalid_argument);
}
