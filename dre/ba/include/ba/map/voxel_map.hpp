// voxel_map.hpp
#pragma once

#include <ankerl/unordered_dense.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include <lgmath/se2/Transformation.hpp>
#include <lgmath/se3/Transformation.hpp>
#include <ba/scans/manager.hpp>

namespace ba {

class VoxelMap {
public:
	using Index = std::pair<int32_t, int32_t>;
	using Coord = std::pair<double, double>;

	explicit VoxelMap(double res);
	explicit VoxelMap(const std::string& filepath);

	// Convert world coordinates (meters) to voxel indices
	Index index(double x, double y) const;

	// Number of stored voxels
	std::size_t size() const;

	// Poses the map was built from, each with the timestamp (us) of its scan
	const std::vector<lgmath::se2::Transformation>& poses() const { return poses_; }
	const std::vector<int64_t>& pose_timestamps() const { return pose_timestamps_; }
	void set_poses(const std::vector<int64_t>& timestamps, const std::vector<lgmath::se2::Transformation>& poses);

	// Sequence the map was built from
	const std::string& sequence_id() const { return sequence_id_; }
	void set_sequence_id(const std::string& sequence_id) { sequence_id_ = sequence_id; }

	// Return bounds of the voxel map in meters
	std::pair<double, double> x_bounds() const { return x_bounds_; }
	std::pair<double, double> y_bounds() const { return y_bounds_; }

	Coord voxel_to_coord(Index idx) const;

	void init_voxel(Index idx);

	// Create or set a voxel intensity at integer coordinates
	void add_single_voxel(int32_t a, int32_t b, double intensity);

	// Create or set a voxel intensity at cartesian coordinates in meters
	void add_single_voxel(double x, double y, double intensity);

	// Reset all intensities to 0.0
	void zero_out();

	// Fill all existing voxels with random values in [min_val, max_val]
	void randomize(uint32_t seed = 0); /* deterministic if seed!=0 */

	void overwrite(Scan& scan);

	// Initialize empty voxels in a square window around pose within max_dist
	// If SE3 pose provided, only the SE2 components are used
	void init_map(const lgmath::se2::Transformation& pose, double max_dist, int64_t timestamp);
	void init_map(const lgmath::se3::Transformation& pose, double max_dist, int64_t timestamp);

	// Get all voxel indices within max_dist of a given pose
	std::vector<Index> get_voxels_in_range(const lgmath::se2::Transformation& pose, double max_dist) const;

	// Return sorted voxel keys downsampled by factor in [0,1]; 1.0 means no downsample
	std::vector<Index> get_sorted_keys_downsampled(double downsample_factor = 1.0) const;

	// Direct access helpers
	bool contains(Index idx) const;
	double& at(Index idx);
	const double& at(Index idx) const;

	// Resolution access
	double res() const { return res_; }

	// Visualize as pixel image (for debugging)
	void visualize(double downsample_factor = 1.0) const;

	// Binary file layout (little endian):
	//   uint32 sequence_id length, sequence_id bytes (UTF-8)
	//   double res, uint32 num_poses, uint32 num_voxels
	//   num_poses x (int64 timestamp_us, double x, double y, double yaw)
	//   num_voxels x (int32 x, int32 y, double intensity)
	void save_to_file(const std::string& filepath) const;
	void load_from_file(const std::string& filepath);

	void clear_pose_data() {
		pose_timestamps_.clear();
		poses_.clear();
	}

private:
	double res_;
	std::string sequence_id_;
	std::vector<int64_t> pose_timestamps_;
	std::vector<lgmath::se2::Transformation> poses_;
	ankerl::unordered_dense::map<Index, double> voxels_;
	std::pair<double, double> x_bounds_;
	std::pair<double, double> y_bounds_;
};

} // namespace ba
