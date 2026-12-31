# DRE: Direct Radar Estimation

`dre` is a ROS 2 package that brings together the full ASRL direct-radar estimation stack for online operation and real-time visualization in RViz2:

- **Dr-PoGO** (Direct Radar Pose-Graph Optimization, preprint [here](https://arxiv.org/abs/2605.04806)): combines **Direct Radar Odometry (DRO)** with **RaPlace** loop-closure detection and a **pose-graph optimizer** to produce globally consistent trajectories from FMCW radar data.
- **Dr-BA** (Direct Radar Bundle Adjustment, from the [Dr-BA](https://arxiv.org/abs/2605.07041) paper): here used live to incrementally build a persistent voxel map from DRO's local maps and pose-graph-corrected poses (no bundle-adjustment refinement online — that stays an offline step).
- **DRL** (Direct Radar Localization): localizes a live DRO stream against a previously built voxel map.

This package was formed by merging the online ROS 2 pipeline from `dr_pogo` with the mapping and localization code from the offline `dr_ba` repository, so all four estimation stages can now run live against a single vendored `ba` library. An `offline` branch of the original Dr-PoGO repo still contains the standalone version of that pipeline as used in its paper.

If you find this code useful, please consider citing our papers:

**Dr-PoGO**
```
@inproceedings{legentil2026drpogo,
  title={Dr-PoGO: Direct Radar Pose-Graph Optimization},
    author={{Le Gentil}, Cedric, Weican, Li, Brizi, Leonardo, Barfoot, Timothy D.},
  booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2026}
}
```

**DRO**
```
@inproceedings{legentil2025dro,
  title={Dro: Doppler-aware direct radar odometry},
  author={{Le Gentil}, Cedric, Brizi, Leonardo, Lisus, Daniil, Qiao, Xinyuan, Grisetti, Giorgio, Barfoot, Timothy D.},
  booktitle={Robotics: Science and Systems (RSS)},
  year={2025}
}
```

**Dr-BA**
```
@article{legentil2026drba,
  title={Dr-BA: Separable Optimization for Direct Radar Bundle Adjustment \& Localization},
  author={{Le Gentil}, Cedric and Barfoot, Timothy D.},
  journal={arXiv preprint arXiv:2605.07041},
  year={2026}
}
```

The loop-closure detection module is directly adapted from RaPlace's original code [here](https://github.com/hyesu-jang/RaPlace), so please also consider citing their work.

## Architecture overview

`mode_node` (Python) is the process manager `mode_launch.py` starts: given a `mode` (see [Launch a pipeline](#2-launch-a-pipeline)), it launches exactly the nodes below that mode needs as raw subprocesses (so it fully owns their lifecycle), and republishes the active mode on `/operational_mode` so long-lived nodes can tell what's going on around them.

### Data source (optional)

Not started by `mode_launch.py` — run manually alongside a pipeline, or replaced entirely by your own live data (see [Feed it data](#3-feed-it-data-playback-or-live)).

| Node | Language | Role |
|------|----------|------|
| `dataset_player` | Python | Replays a recorded sequence (Boreas, CANOE, or any dataset with an adapter) as the three input topics (`/dre/radar/image`, `/dre/radar/info`, `/dre/imu`) |

### Dr-PoGO pipeline (odometry, loop closure, pose graph)

| Node | Language | Role |
|------|----------|------|
| `dro_node` | Python | Doppler-aware direct radar odometry |
| `raplace_node` | Python | Loop-closure detection using RaPlace |
| `registration_node` | Python | Feature-based registration and direct refinement of loop-closure transformations |
| `pogo_node` | C++ | Pose-graph optimizer (Ceres) |

### Dr-BA mapping (online, no BA refinement)

| Node | Language | Role |
|------|----------|------|
| `mapping_node` | C++ | Incrementally builds an inverse-variance-weighted voxel map from DRO's local maps and keeps it corrected against pose-graph updates, saving `voxel_map.bin` and keyframe images to disk periodically |
| `map_viz_node` | Python | Renders the on-disk voxel map (whichever `/map_path` it is pointed at) as an image topic, with an optional live pose overlay |

### Dr-BA (offline bundle adjustment)

| Program | Language | Role |
|---------|----------|------|
| `dr_ba` | C++ | Jointly optimizes the keyframe poses and the voxel map of a recorded sequence from the local maps DRO saved, starting from the Dr-PoGO (or DRO) trajectory |

### DRL (localization against a pre-built map)

| Node | Language | Role |
|------|----------|------|
| `loc_node` | C++ | Loads a `voxel_map.bin`, aligns each incoming DRO local map against it via direct optimization (seeded by DRO's relative motion), publishes a `DRLEstimate` and saves the trajectory |
| `initial_pose_selector` | Python | Publishes the map pose of DRO's odometry origin, which seeds `loc_node`: the map origin (`init_mode: start`), from a click on the map (`init_mode: selector`) or from ground truth (`init_mode: gt`) |
| `loc_viz_node` | Python | Visualizes the live scan overlaid on the map plus the current pose estimate |

## Dependencies

### ROS 2 (provided by your ROS 2 installation)
- `rclpy`, `rclcpp`
- `sensor_msgs`, `nav_msgs`, `geometry_msgs`, `std_msgs`
- `message_filters`
- `cv_bridge`
- `yaml-cpp`

### C++ libraries (system)
- [Ceres Solver](http://ceres-solver.org/)
- [Eigen3](https://eigen.tuxfamily.org/)
- OpenCV
- OpenMP

These can typically be installed via your package manager (e.g., `sudo apt install libceres-dev libeigen3-dev libopencv-dev` on Ubuntu).

### C++ libraries (vendored, git submodules)
The `dre/ba` directory vendors the Dr-BA library (`voxel_map`, `local_map_scan`, and the BA/localization solvers) along with its own dependencies as submodules under `dre/ba/deps/`:
- [`lgmath`](https://github.com/utiasASRL/lgmath) — Lie-group math (SE(2)/SO(2) transformations)
- [`unordered_dense`](https://github.com/martinus/unordered_dense) — fast hash map used by the voxel map

Make sure to clone with `--recurse-submodules` (or run `git submodule update --init --recursive` after cloning).

### Python (pip)
Install all Python dependencies with:
```bash
pip install -r requirements.txt
```

The `requirements.txt` covers: `numpy`, `pandas`, `scipy`, `scikit-learn`, `scikit-image`, `opencv-python`, `matplotlib`, `PyYAML`, `pyboreas`, `torch`, `torchvision`.

Other datasets need their devkit only when used, listed in `requirements-<dataset>.txt` (e.g. `pip install -r requirements-canoe.txt` for [pycanoe](https://github.com/utiasASRL/pycanoe)).

## Build

First clone this repository (with submodules) into your ROS 2 workspace's `src/` directory, then build with:
```bash
cd <your_ros2_workspace>/src
git clone --recurse-submodules git@github.com:utiasASRL/dre.git
```

Then build the workspace with:
```bash
cd <your_ros2_workspace>
colcon build --packages-select dre --symlink-install
source install/setup.bash
```

`--symlink-install` is required: it installs config files as symlinks back to `src/`, so editing a config takes effect immediately without rebuilding.

## Usage

### 1. Prepare the config files

`config/config_dro.yaml` ships populated with Boreas RT defaults (also kept as a reference preset under `config/templates/`) — edit it directly, or restore it from the template if needed.
For MulRan, convert the downloaded sequences with `python3 prepare_mulran.py -i <raw folder> -o <converted folder>` (see its header for details; it applies one radar/IMU calibration to the whole dataset, estimated with `calibrate_mulran.py`), then copy `config/templates/config_dro_mulran.yaml` over `config/config_dro.yaml`. Note that the ground truth of the DCC sequences has a scale error: compared with the radar scans, it is too short by about 1.9% (DCC01), 0.8% (DCC02) and 0.6% (DCC03), and the GPS confirms it for DCC01 and DCC03. It is used as it is, so this error is part of their results. KAIST and Riverside are within about 0.2%.
For CANOE, copy `config/templates/config_dro_canoe.yaml` over `config/config_dro.yaml`.
For the original Boreas (2020-2021), copy `config/templates/config_dro_boreas.yaml` over `config/config_dro.yaml` (or pass it as `DRO_CONFIG` to `batches/supervisor.sh`). It covers both sides of the radar update of 2021-09-21: the range correction for the vehicle's speed differs between the two radars, so its factor is picked from the range resolution of the scans (`radar.beta_corr_fact_by_resolution`, used instead of `beta_corr_fact`).
You can also customize the RaPlace, registration, pose-graph, mapping, and localization config files if desired (all parameters should have reasonable defaults though).

Note that by default, the registration node is set to use GPU if available. Depending on your hardware and the size of the local maps, this may slow down the processing of DRO's odometry (both nodes can compete for GPU resources). If you want to disable GPU usage for loop registration, simply set `use_gpu_if_available: false` in the `config/config_registration.yaml` file. It will be slower to compute the loop registration (using only 1 CPU thread), but DRO's behaviour will be more predictable.

### 2. Launch a pipeline

`mode_launch.py` is the single entry point: it starts a `mode_node`, which itself launches (and, on a later re-launch with a different `mode`, restarts) whichever set of nodes the requested `mode` needs, plus a matching RViz preset.

```bash
ros2 launch dre mode_launch.py mode:=mapping
```

| Argument | Default | Description |
|----------|---------|--------------|
| `mode` | `dro` | Which pipeline to run: `dro`, `pogo`, `mapping`, or `localization` (see `mode_node.py`'s `MODE_TABLE`) |
| `headless` | `false` | If `true`, skip RViz for the chosen mode |
| `save_ba_inputs` | `false` | If `true`, DRO also saves the local maps, their poses and cumulative returns used by offline Dr-BA (see below) |
| `dds_profile` | `config/fastdds_shm.xml` | Fast DDS profile of the launched nodes, set as `FASTRTPS_DEFAULT_PROFILES_FILE` (the per-pipeline launch files take it too) |

| Mode | Nodes started | Use case |
|------|---------------|----------|
| `dro` | `dro_node` + RViz | Odometry only |
| `pogo` | `dro_node`, `raplace_node`, `registration_node`, `pogo_node` + RViz | Dr-PoGO pipeline (odometry + loop closure + pose graph, no mapping) |
| `mapping` | All of the above plus `mapping_node`, `map_viz_node` | Full online pipeline: odometry, loop closure, pose graph, and live voxel-map building |
| `localization` | `dro_node`, `loc_node`, `initial_pose_selector`, `loc_viz_node`, `map_viz_node` + RViz | Localize live DRO output against a voxel map built in a previous run (DRL) |

**Transport:** DRO publishes two 2401×2401 images per frame (local map and cumulative returns, 5.8 MB each). With Fast DDS's default shared-memory settings, or over UDP, these are split into fragments, and a lost fragment holds back delivery of the following frames until it is resent: on long live runs `loc_node` then receives the local maps in bursts, up to ~2 s late. `config/fastdds_shm.xml` gives shared memory room for whole images and keeps UDP on localhost; with it, local maps reach `loc_node` ~1 ms after being published. The launch files set it for the nodes they start; give it to `dataset_player` too when replaying at a real-time rate (`export FASTRTPS_DEFAULT_PROFILES_FILE=$(ros2 pkg prefix dre)/share/dre/config/fastdds_shm.xml`).

`mode_node` also publishes the active mode (latched) on `/operational_mode`, which nodes that behave differently per mode (e.g. `raplace_node`, querying vs. inserting into its history) read to know what's going on around them.

<details>
<summary>Legacy per-pipeline launch files (superseded by <code>mode_launch.py</code>)</summary>

`dro_launch.py`, `dr_pogo_launch.py`, `mapping_launch.py`, `dre_launch.py`, and `drl_launch.py` still exist and work, but each only covers one fixed pipeline (`dre_launch.py` and `mapping_launch.py` are identical to each other, and to `mode_launch.py mode:=mapping`; the others map to `mode_launch.py mode:=dro/pogo/localization` respectively). Prefer `mode_launch.py` going forward.

</details>

**Note:** The DRO code will attempt to leverage torch compilation if the `config/config_dro.yaml` file contains the following parameters:
```yaml
radar:
  nb_azimuths: XXX
  doppler_enabled: true/false
  resolution: Y.YYYY
```
If you chose to enable compilation, the initialization of the `dro_node` will take significantly longer (something like 30sec?). When the comilation is done and DRO is ready to process data, you should see the following message in the terminal:
```[INFO] [dro_node]: DRO ready
```
If you want to disable compilation, simply remove one of the above parameters from the config file (e.g., `resolution`).

### 3. Feed it data: playback or live

`dro_node` (and everything downstream of it) doesn't care where its input comes from — it just needs these three topics published:

| Topic | Type | Notes |
|-------|------|-------|
| `/dre/radar/image` | `sensor_msgs/Image` | Radar chirp data as an image |
| `/dre/radar/info` | `dre/RadarInfo` | Per-scan metadata (azimuths, timestamps, resolution); time-synchronized against `/dre/radar/image` |
| `/dre/imu` | `sensor_msgs/Imu` | Buffered and matched to each radar scan's time span (waits up to 0.2s for IMU coverage before giving up on a scan) |

**Option A — replay a recorded sequence:**
```bash
ros2 run dre dataset_player -p <path_to_sequence> -r <playback_rate> [-d <dataset>]
# Example:
ros2 run dre dataset_player -p /data/boreas/boreas-2024-12-03-12-54 -r 1.0
```
The dataset (`boreas`, `canoe` or `mulran`) is detected from the sequence folder, or given with `-d`.
You can also make it play as fast as DRO allows by setting `-r 0` (preventing to wait between messages if your hardware is fast enough to process the data faster than real-time, and allows for slower hardware to keep up by slowing down the playback rate as needed).

**Option A-bis — batch-run a whole dataset folder:** `run_batch.py` runs DRO over every sequence in a folder and evaluates the lot at the end. `dro_node` learns its output sequence folder from the first `RadarInfo` message and never re-initializes, so the script starts a fresh `dro_node` per sequence, waits for it to log `DRO ready`, replays the sequence, and tears it down before moving on.

```bash
python3 run_batch.py -d /path/to/boreas_data
```

By default it replays offline (`-r 0`, no waiting between frames), writes to `output/poses/<sequence_id>/` (the same tree `mode_launch.py` uses), keeps a per-sequence log under `output/poses/logs/`, and runs `evaluate.py` at the end against the ground truth of `-d`.

| Argument | Default | Description |
|----------|---------|-------------|
| `-d`, `--data_dir` | *(required)* | Folder containing the sequence folders |
| `--dataset` | detected | Dataset adapter |
| `-o`, `--output_path` | `output/poses` | Root folder for the per-sequence DRO output |
| `--start_frame`, `--nb_frames` | `0`, all | Only replay part of each sequence |
| `--mode` | `dro` | `dro` runs DRO alone; `pogo` also runs loop closure and the pose graph (Dr-PoGO) |
| `--ba_inputs` | `false` | Also save the inputs of offline Dr-BA (several GB per sequence) |
| `--submaps` | `false` | Also build the DRTR teach submaps (`drtr/`, see step 6) with `submap_node` |
| `--submap_config` | `config/config_submaps.yaml` | Submap config of `--submaps` |
| `--dro_config` | `config/config_dro.yaml` | DRO config file |
| `--pogo_startup_delay` | `10` | Seconds to let the `pogo`-mode nodes start after DRO is ready |
| `--pogo_settle` | `60` | Seconds to keep the `pogo`-mode nodes running after the replay, for in-flight loop closures |
| `-s`, `--sequences` | all | Only run these sequence IDs |
| `-r`, `--playback_rate` | `0.0` | `dataset_player` playback rate; `0` means offline |
| `--skip_existing` | `false` | Skip sequences that previously ran to completion (resume a batch); sequences that stalled or crashed are re-run |
| `--startup_timeout` | `300` | Seconds to wait for `dro_node` to report it is ready (torch compilation is slow) |
| `--sequence_timeout` | `7200` | Seconds to wait for one sequence to finish replaying |
| `--stall_timeout` | `120` | Abort a sequence if no radar frame is processed for this long (`0` disables) |
| `--dds_profile` | `config/fastdds_shm.xml` | Fast DDS profile of the nodes and the player, set as `FASTRTPS_DEFAULT_PROFILES_FILE` (empty keeps the inherited one) |
| `--no_eval` | `false` | Run the sequences only, skip `evaluate.py` |
| `--no_progress` | `false` | Don't print the per-frame progress readout |
| `-v`, `--verbose` | `false` | Echo `dro_node`'s and `dataset_player`'s output to the terminal as well as the log (replaces the progress readout) |

While a sequence replays, progress is reported per frame:
```
[3/72] boreas-2024-12-03-13-34
  dro_node ready, replaying (rate 0.0) ...
  frame 600/3948 ( 15.2%) |  9.0 fps | elapsed 01:06 | eta 06:12
```
On a terminal this rewrites one line in place; when the output is redirected to a file (a batch left running under `nohup`, say) it prints a new line every 100 frames instead.

A sequence that stops advancing for `--stall_timeout` seconds is aborted and the batch moves on, so one wedged sequence can't consume an unattended overnight run. A sequence that replays all the way through gets a `batch_complete.json` marker next to its output; `--skip_existing` keys off that marker, so resuming a batch re-runs the sequences that stalled rather than skipping them because a partial `odometry_result` file happens to exist.

The evaluation can also be run on its own, on DRO and Dr-PoGO results, and on several results folders side by side:
```bash
python3 evaluate.py output/poses --data /path/to/boreas_data [--plots]
```
Trajectories are evaluated at the ground-truth poses only, and need an estimate at the timestamp of each of them (Dr-BA: at its keyframes); scans without ground truth are ignored, and a missing estimate, e.g. from a run on part of a sequence, raises an exception. It reports the 2D KITTI drift, ATE (after a rigid 2D alignment) and end-point error of each sequence, writes them to `<sequence_id>/<sequence_id>_errors.csv` and `summary.csv`, and with `--plots` saves the aligned trajectories and loop closures.

**Adding a dataset:** write a subclass of `RadarSequence` in `dre/radar_datasets/` and add it to `DATASETS` in `dre/radar_datasets/__init__.py`; `dataset_player`, `run_batch.py` and `evaluate.py` then support it. It provides:

| Method | Returns |
|--------|---------|
| `matches(path)` | Whether `path` is a sequence folder of this dataset |
| `scan_stamps_us()` | Timestamp of each scan (µs); results are reported at these timestamps |
| `load_scan(i)` | A `RadarScan`: per-azimuth timestamps, azimuths and chirp flags, polar image in [0, 1], range resolution |
| `imu()` | Gyro timestamps (µs) and angular velocities (rad/s) in the radar frame |
| `gt_radar_poses()` | Optional: ground-truth timestamps (µs) and `T_world_radar` poses, for `evaluate.py`: one per scan with ground truth, at the scan's timestamp |
| `sequence_group()` | Optional: a label to average results over |

Import the dataset's devkit with `require(module, "requirements-<dataset>.txt")` inside the adapter, so it is only needed when that dataset is used. See `boreas.py`, `canoe.py` and `mulran.py` for examples. Rebuild the workspace after adding a file, so that it is installed.

**Option B — feed live data:** publish the same three topics yourself (e.g. from a radar driver node) instead of running `dataset_player`. As long as the types and timestamps line up, the rest of the pipeline behaves identically to playback.

### 4. Localize against a previously built map (DRL)

Point `config/config_loc.yaml`'s `map_path` at a `voxel_map.bin` produced by an offline `dr_ba` run (or a previous `mapping_node` run) and choose `init_mode`, which sets where DRO's odometry origin is in the map: `start` assumes the vehicle starts at the map's origin (the first pose of the mapping sequence), `selector` lets you click the vehicle's current pose on the map, and `gt` computes it from the ground truth of both sequences (found under `gt_data_path`; only `initial_pose_selector` reads ground truth, `loc_node` never does). Then launch, and feed it data as in step 3:
```bash
ros2 launch dre mode_launch.py mode:=localization
ros2 run dre dataset_player -p <path_to_sequence> -r 1.0
```
The first frame starts from that origin composed with DRO's pose; each later frame starts from the previous estimate moved by DRO's relative motion, then is aligned to the map. Its `frame_processing` and `optimization` blocks use the same keys as `ba/ba_config.yaml`, and the scan blur is the same function `dr_ba` uses, so keep them matched to the map's settings. With `use_cumul_thresh`, measurements are gated by DRO's cumulative returns as in Dr-BA. Results go to `output/loc/<sequence_id>/`.

### 5. Build a map offline with Dr-BA

Dr-BA refines a whole recorded sequence at once. It needs DRO's local maps, their poses and cumulative returns, and the Dr-PoGO trajectory to start from, all saved in one run with `save_ba_inputs`:
```bash
python3 run_batch.py -d /path/to/boreas_data -s <sequence_id> --mode pogo --ba_inputs
# or, with live playback: ros2 launch dre mode_launch.py mode:=pogo save_ba_inputs:=true
```
Keep the default offline playback (`-r 0`): saving adds about 100 ms per scan, so in real time DRO falls behind and drops scans ("dropping oldest radar" in its log).

Then run the bundle adjustment, with `config/ba/ba_config.yaml` (its `seq_id` or the second argument picks the sequence):
```bash
ros2 run dre dr_ba [config.yaml] [sequence_id]
```
It reads `output/poses/<sequence_id>/` and writes `output/ba/<sequence_id>/` (both relative to the config file, set by `meas_path` and `output_path`). `init_poses` chooses the starting trajectory: `pogo`, `dro`, or `file` for any `timestamp(us) x y theta` file given in `init_poses_file`. `rel_pose_prior` sets the odometry factors, which tie each pair of consecutive keyframes with DRO's odometry, after removing the gyro bias estimated by Dr-PoGO (`gyro_bias.txt`): `translation_std` and `rotation_std` are per pair, and `use_pose_prior: false` turns them off. These standard deviations are smaller than the real odometry error on purpose, to balance an image cost that counts neighbouring voxels as independent measurements.

Dr-BA uses no ground truth; evaluate its trajectory like the others:
```bash
python3 evaluate.py output/ba --data /path/to/boreas_data
```
Each keyframe measures voxels within `max_dist` of it, so only that part of its local map is loaded. `max_memory_gb` bounds the RAM used for keyframes and the solve (0, the default, takes 80% of the memory available at start). If all keyframes don't fit, `dr_ba` splits the map into square tiles, processed one at a time, picking the largest tile size (at most 100 m) whose keyframes fit; it stops if even small tiles don't fit. The tiling does not change the result: more memory only means fewer reloads. A full Boreas sequence (about 1250 keyframes) fits in one tile in about 12 GB and takes about 1 min on 16 threads.

The resulting `voxel_map.bin` can be used for localization (step 4).

### 6. Teach and repeat (DRTR)

DRTR (direct radar teach and repeat, as in VTR's direct radar pipeline) localizes each live scan against one teach-run local map instead of a global map. In the teach run, each frame's blurred local map is scored against the last submap's (cosine similarity after undoing the relative pose), and a new submap is made from the frame when the score drops below `min_score` (or past `max_translation` m / `max_rotation` °), set in `config/config_submaps.yaml`. Each submap is a `voxel_map.bin`, the blurred local map sampled on the map's 1 m voxel grid, with its frame's pose; a DRTR map is the folder of them, and a Dr-BA map is the same thing with one file. `submap_node` builds them live from DRO's local maps. Use `config/templates/config_dro_boreas_drtr.yaml` (VTR's local map settings) for both the teach and the repeat runs. For the original Boreas (2020-2021), use `config/templates/config_dro_boreas_original_drtr.yaml` for both; a repeat can use a teach run from the other side of the radar update of 2021-09-21:
```bash
python3 run_batch.py -d /path/to/boreas_data -s <teach_sequence> --submaps \
    --dro_config config/templates/config_dro_boreas_drtr.yaml
```
`run_batch.py` passes `--submap_config` (default `config/config_submaps.yaml`) to `submap_node` as its `config_file`, and copies it next to the results. The same submaps can be built afterwards from a run saved with `--ba_inputs`, with `python3 build_submaps.py output/poses/<sequence_id>` (`--poses` takes other poses of the local maps, e.g. Dr-BA's; `--name` picks another output folder; `--config` picks the submap config, and each option can be overridden, e.g. `--min_score 0.9`).

To repeat, run `loc_node` with `config/templates/config_loc_drtr.yaml` (`map_path` the teach run's `drtr/` folder; `initial_pose_selector`'s `gt` mode takes the teach sequence and start from it) next to a `dro_node` with the same DRO config. Each frame is aligned to the voxel map holding its reference map pose (a submap's pose, or a Dr-BA keyframe), the one closest to its predicted pose. `loc_mode` sets where it is searched: `teach_and_repeat`, used here, only looks within `search_window` poses of the previous one, as the repeat must follow the teach route (the first scan, within the first `start_window` poses; 0 to start anywhere on the route); `global` (default) looks in the whole map, for any route within the mapped area. The template also has VTR's localization settings (no range limit, no cumulative-return gating). Besides `drl_traj.txt`, `loc_node` writes `rel_loc.txt` (`t_us ref_t_us x y theta`: the pose of the scan in the frame of that reference pose). `drtr_eval.py` scores these as VTR's results are scored, with pyboreas' localization evaluation (errors relative to the reference pose, every frame of the repeat needed), for DRTR and Dr-BA maps alike:
```bash
python3 drtr_eval.py output/loc --teach <teach_sequence> --data /path/to/boreas_data [--ref <VTR results>]
```

## Configuration

All YAML config files live under `config/`.

| File | Node | Key parameters |
|------|------|----------------|
| `config_dro.yaml` | `dro_node` | Sensor extrinsics (`T_axle_radar`), range limits, GP lengthscales, rejection of the Doppler returns of moving objects: by sector (`doppler_outlier_rejection`, `doppler_outlier_tol_vel`), and at low speed with a map of the static objects (`doppler.static_mask` and the `static_*` parameters), correction of the position at the beginning of each scan (`position_state`, `position_prior`) |
| `config_raplace.yaml` | `raplace_node` | `min_time_diff`, `min_travel_dist`, `max_odom_drift`, `max_img_size`, `keyframe_dist`, `keyframe_angle` |
| `config_registration.yaml` | `registration_node` | `lowe_ratio`, `ransac_thr`, `max_img_size`, `use_gpu_if_available` |
| `config_pogo.yaml` | `pogo_node` | Odometry/loop noise std-devs, loss scales, `estimate_bias` |
| `config_mapping.yaml` | `mapping_node` | `voxel_map_resolution`, `max_dist`, keyframe gate (`max_kf_dist`, `max_kf_rot`), intensity noise model, worker-thread throttling (`max_moved_per_update`, `min_moved_per_update`) |
| `fastdds_shm.xml` | all nodes (via the launch files) | Fast DDS profile: large shared-memory segment for the local map images, UDP on localhost only |
| `config_loc.yaml` | `loc_node`, `initial_pose_selector`, `loc_viz_node` | `map_path` (a `voxel_map.bin` or a folder of them), `loc_mode` (`global` or `teach_and_repeat`), `search_window`, `start_window`, `init_mode`, scan blurring (`init_blur`, `frame_processing`) and optimization parameters |
| `config_submaps.yaml` | `submap_node`, `build_submaps.py` | DRTR submap creation (`min_score`, `max_translation`, `max_rotation`), blur and voxel size |
| `ba/ba_config.yaml` | `dr_ba` | Input/output folders, sequence, initial trajectory, keyframe gate, voxel resolution, scan blurring, optimization parameters and odometry factors (`rel_pose_prior`) |

## Custom messages

| Message | Fields |
|---------|--------|
| `RadarInfo` | Radar scan metadata (timestamps, frequency, etc.) |
| `LocalMapInfo` | Accumulated local map header, resolution, 2-D pose (`x`, `y`, `theta`) |
| `LoopCandidate` | Query/candidate timestamps, match score, image paths, local map resolution |
| `DRLEstimate` | Localization pose (`x`, `y`, `theta`) with solver `iterations` and final `cost` |

## Output

Atop ROS2 topics shown in RViz, the pipeline outputs the following. With `mode_launch.py`, output lives under the `dre` package's source directory (not the install space, so it survives a clean rebuild) at `output/poses/<sequence_id>/` (DRO/pogo) and `output/maps/<sequence_id>/` (mapping) — each node nests its own `<sequence_id>` subdirectory, learned from the first `RadarInfo` message:
All results are timestamped (µs) with the timestamp of their radar scan, as given by the dataset (the file name of Boreas and CANOE scans).
- `odometry_result/<sequence_id>.txt`: DRO odometry trajectory using the Boreas format.
- `dro_config.yaml`: the DRO options the run used; `dr_ba` reads the local map resolution from it.
- `diagnostics/nb_residuals.csv` (only with `log.save_diagnostics: true` in `config_dro.yaml`): per-scan number of Doppler/direct residuals and of Doppler sectors rejected as outliers.
- `pose_graph_traj.txt`: Pose-graph optimized trajectory in `timestamp(us) x y theta` format.
- `loop_closures.csv`: Accepted loop closures, as the pose (`x y theta`) of scan `t_j` in the frame of scan `t_i`.
- `gyro_bias.txt` (only after a loop closure): gyro bias estimated by the pose graph for each pair of consecutive scans, `t_i(us) t_j(us) bias(rad/s)`, on top of the bias DRO already removes. Dr-BA removes it from the odometry of its factors.
- `<sequence_id>_errors.csv`, plots: written by `evaluate.py`.
- `local_maps/`, `odometry_2d/<sequence_id>.txt`, `cumulated_returns/` (only with `save_ba_inputs`): DRO's local map and cumulative returns at each scan, and its `timestamp(us) x y theta` pose there; the inputs of offline Dr-BA.
- `drtr/<id>.bin` (only with `submap_node`): the DRTR teach submaps, voxel maps in DRO's frame, each with the pose of the frame it was made from.
- `voxel_map.bin`, `local_maps/`, `cumulated_returns/`: `mapping_node`'s persistent voxel map and the keyframe images backing it.
- `output/loc/<sequence_id>/drl_traj.txt` (`timestamp(us) x y theta`, in the map frame), `rel_loc.txt` (the pose relative to the reference map pose, see step 6), `drl_stats.csv` (iterations, cost, voxels used, standard deviations, runtime per frame and per stage, and the wall times in ns at which the callback started and the estimate was published), `pub_times.csv` (wall times in ns at which each radar scan and DRO local map was published and was received, for end-to-end latency) and `map_info.txt` (the map localized against): written by `loc_node`.

`dr_ba` writes `output/ba/<sequence_id>/`: `voxel_map.bin`, `ba_traj.txt` (keyframe trajectory, `timestamp(us) x y theta`), `cost_history.csv` (one row per cost evaluation: `evaluation,cost,accepted,alpha,step_norm`; rejected evaluations are undone and retried with a smaller `alpha`) and a copy of its config. It also writes `voxel_map.png` and `cost_history.png`, which `dre/ba/plot_voxel_map.py <dir>` and `dre/ba/plot_cost_history.py <dir>` can redo.

A `voxel_map.bin` holds, little endian: the sequence ID (`uint32` length then UTF-8 bytes), the resolution (`double`), the number of poses and of voxels (`uint32` each), each pose the map was built from (`int64` timestamp in µs, `double` x, y, yaw), then each voxel (`int32` x and y indices, `double` intensity). `dre/ba/voxel_map_io.py` reads it in Python. Maps and trajectories are in the radar frame (z down on Boreas and CANOE), so the viewers and `evaluate.py`'s plots always flip y and yaw to show them from above (axis labelled `-y`).

(The legacy `dre_launch.py`/`mapping_launch.py` instead default to the install space, under `<ros2_ws>/install/dre/share/dre/<sequence_id>/`, with the map tree rooted at `output/boreas-live/` via their `map_output_path` argument.)

### Unused features to consider removing

These DRO options are off in `config/config_dro.yaml` and in every template except the DRTR ones (`config_dro_boreas_drtr.yaml`, and `config_dro_boreas_original_drtr.yaml` for the first option only). They can go once DRTR is tested without them:

- `direct.local_map_alpha_ramp_vel`: slows the local map update down at low speed. With the static mask and the position state (and no Doppler fade-out), it loses distance in stop-and-go traffic: on the 7 worst of the 71 Boreas RT sequences, the error over 5 m goes from 6.5 to 14.4 cm.
- `estimation.doppler_fade_min_vel`, `estimation.doppler_fade_max_vel`: fade-out of the Doppler cost at low speed. Replaced by `doppler.static_mask`, and can diverge with `position_state`.
- `direct.gp_intensity`: direct cost and local map built from the GP-smoothed Doppler images instead of the raw scan.

### TODOs

- [ ] Making the dense loop registration refinement faster !! (need to profile first)
- [ ] Improving documentation
- [ ] Looking at making DRO even faster? (real time on my RTX 500 Mobile GPU (30W), so not a priority)
- [ ] Adding the 3D odometry output as for 3DRO
- [ ] Adding a live-switchable `"dre"` mode to `mode_launch.py` that demotes nodes to idle instead of fully restarting them on a mode switch (needs each node to support demotion first)
- [ ] Retiring the legacy per-pipeline launch files now that `mode_launch.py` covers all four pipelines
