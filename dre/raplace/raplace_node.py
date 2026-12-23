#!/usr/bin/env python3
# Small thread pools: the default (one thread per core) wastes CPU on small operations and slows
# the node down when the other nodes run alongside it; set before numpy/torch load to apply
import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "2")
# Compile the (single) Radon kernel in this process: otherwise torch.compile starts a pool of compile
# workers, one per core, that stays alive with the node (~0.6 GB on a 16-core machine)
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
import time
from dataclasses import dataclass
from typing import List

import cv2
cv2.setNumThreads(2)
import numpy as np
import torch
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
import yaml
import message_filters

from dre.msg import LoopCandidate
from dre.msg import LocalMapInfo


def radon(image: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Radon transform of the centred square: rotate about its centre (bilinear, zero fill), sum columns."""
    image = image.astype(np.float32) / 255.0 if image.dtype == np.uint8 else image.astype(np.float32)
    # Centred square crop
    n = min(image.shape)
    r0 = int(np.ceil((image.shape[0] - n) / 2))
    c0 = int(np.ceil((image.shape[1] - n) / 2))
    image = image[r0:r0 + n, c0:c0 + n]
    center = n // 2
    out = np.empty((n, len(theta)))
    for i, angle in enumerate(np.deg2rad(theta)):
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        # Maps output pixels to input pixels
        rotation = np.array([[cos_a, sin_a, -center * (cos_a + sin_a - 1)],
                             [-sin_a, cos_a, -center * (cos_a - sin_a - 1)]])
        rotated = cv2.warpAffine(image, rotation, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        out[:, i] = rotated.sum(axis=0, dtype=np.float64)
    return out


# Column sums (n, A) of the rotations of the (n, n) image: OpenCV's warpAffine arithmetic (coordinates in
# 1/1024 then 1/32 pixel fixed point, bilinear with zero outside), from the per-angle fixed-point terms
# of the columns (adelta, bdelta) and rows (X0, Y0)
def rotatedColumnSums(img, X0, Y0, adelta, bdelta):
    n = img.shape[0]
    X = (X0.unsqueeze(1) + adelta.unsqueeze(2)) >> 5
    Y = (Y0.unsqueeze(1) + bdelta.unsqueeze(2)) >> 5
    xi, yi = X >> 5, Y >> 5
    fx = (X & 31).float() * (1.0 / 32)
    fy = (Y & 31).float() * (1.0 / 32)
    flat = img.reshape(-1)

    def tap(yy, xx):
        valid = (yy >= 0) & (yy < n) & (xx >= 0) & (xx < n)
        return torch.where(valid, flat[(yy.clamp(0, n - 1) * n + xx.clamp(0, n - 1)).long()], 0.0)

    rotated = (tap(yi, xi) * ((1 - fx) * (1 - fy)) + tap(yi, xi + 1) * (fx * (1 - fy))
               + tap(yi + 1, xi) * ((1 - fx) * fy) + tap(yi + 1, xi + 1) * (fx * fy))
    return rotated.double().sum(dim=2).T


class RadonGpu:
    """Same as radon() (to the summation order), on the GPU."""
    def __init__(self, theta: np.ndarray) -> None:
        self.theta = theta
        self.terms = {}
        self.column_sums = torch.compile(rotatedColumnSums)

    # Fixed-point terms of warpAffine for an n x n image
    def fixedPointTerms(self, n: int):
        center = n // 2
        idx = np.arange(n)
        terms = [[], [], [], []]
        for angle in np.deg2rad(self.theta):
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            m = np.array([[cos_a, sin_a, -center * (cos_a + sin_a - 1)],
                          [-sin_a, cos_a, -center * (cos_a - sin_a - 1)]])
            terms[0].append(np.rint((m[0, 1] * idx + m[0, 2]) * 1024) + 16)
            terms[1].append(np.rint((m[1, 1] * idx + m[1, 2]) * 1024) + 16)
            terms[2].append(np.rint(m[0, 0] * idx * 1024))
            terms[3].append(np.rint(m[1, 0] * idx * 1024))
        return [torch.tensor(np.array(t), dtype=torch.int32, device="cuda") for t in terms]

    def __call__(self, image: np.ndarray) -> np.ndarray:
        image = image.astype(np.float32) / 255.0 if image.dtype == np.uint8 else image.astype(np.float32)
        n = min(image.shape)
        r0 = int(np.ceil((image.shape[0] - n) / 2))
        c0 = int(np.ceil((image.shape[1] - n) / 2))
        image = np.ascontiguousarray(image[r0:r0 + n, c0:c0 + n])
        if n not in self.terms:
            self.terms[n] = self.fixedPointTerms(n)
        with torch.no_grad():
            return self.column_sums(torch.from_numpy(image).cuda(), *self.terms[n]).cpu().numpy()


@dataclass
class MapEntry:
    index: int
    timestamp_us: int
    image_path: str


class DescriptorStore:
    """Matching descriptors of the history entries, row i for self.entries[i].

    A descriptor is all a history entry needs to be scored against later queries: the conjugated
    FFT, along the first axis, of its sinofft. The sinofft is real, so that FFT is Hermitian and its
    first rows // 2 + 1 rows (rfft) hold all of it; complex64 is enough for the scores (same best
    candidates as complex128, scores within ~1e-7 relative). 77 KiB per entry, against 0.6 MiB for
    the full complex128 FFT plus the float64 sinofft each entry used to keep.

    The descriptors live in one array grown by doubling rather than one array per entry: thousands
    of long-lived arrays interleaved with each frame's freed temporaries fragmented the heap, which
    cost as much again as the descriptors themselves. np.empty's pages only become resident once
    written, so the unused capacity costs no RAM.
    """

    def __init__(self, initial_capacity: int = 1024) -> None:
        self.initial_capacity = initial_capacity
        self.data = None
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def append(self, descriptor: np.ndarray) -> None:
        if self.data is None:
            self.data = np.empty((self.initial_capacity,) + descriptor.shape, descriptor.dtype)
        elif self.size == len(self.data):
            grown = np.empty((2 * len(self.data),) + self.data.shape[1:], self.data.dtype)
            grown[:self.size] = self.data[:self.size]
            self.data = grown
        self.data[self.size] = descriptor
        self.size += 1

    def get(self, ids: np.ndarray) -> np.ndarray:
        return self.data[ids]


class RaplaceNode(Node):
    def __init__(self) -> None:
        super().__init__("raplace_node")
    
        # Read the parameters from config/config_raplace.yaml
        config_file_path = "config/config_raplace.yaml"
        if not os.path.isfile(config_file_path):
            base_path = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            config_file_path = os.path.join(base_path, "share/dre", config_file_path)
            self.output_dir = os.path.join(base_path, "share/dre", "raplace_local_maps")
        else:
            self.output_dir = "raplace_local_maps"
        with open(config_file_path, "r") as f:
            config = yaml.safe_load(f)
        self.max_img_size = config["max_img_size"]
        self.min_time_diff = config["min_time_diff"]
        self.max_odom_drift = config["max_odom_drift"]
        # Minimum distance travelled (along the odometry) between query and candidate.
        # Rejects "loops" made while the vehicle is stopped or crawling for > min_time_diff.
        self.min_travel_dist = config.get("min_travel_dist", 0.0)
        # Keyframes: only the local maps at least keyframe_dist metres or keyframe_angle degrees (of heading)
        # away from the previous keyframe are kept and used for loop closure, the others are skipped.
        # A threshold <= 0 is ignored; with both <= 0, every local map is a keyframe.
        self.keyframe_dist = float(config.get("keyframe_dist", 0.0))
        self.keyframe_angle = np.deg2rad(float(config.get("keyframe_angle", 0.0)))
        self.last_keyframe_pose = None
        self.pix_res = None
        
        self.down_shape = 0.6

        # Ensure the output directory exists and is empty
        if os.path.exists(self.output_dir):
            for filename in os.listdir(self.output_dir):
                file_path = os.path.join(self.output_dir, filename)
                if os.path.isfile(file_path):
                    os.unlink(file_path)
        else:
            os.makedirs(self.output_dir, exist_ok=True)

        self.entries: List[MapEntry] = []
        self.descriptors = DescriptorStore()
        self.theta = np.arange(0, 180)
        if torch.cuda.is_available():
            self.radon = RadonGpu(self.theta)
            self.computeSinofft(np.zeros((self.max_img_size, self.max_img_size), dtype=np.uint8))
        else:
            self.radon = lambda image: radon(image, self.theta)

        # Behavior branches on /operational_mode (published by mode_node, latched):
        # in "localization" mode, self.entries only ever holds place_candidate
        # library entries (see placeCandidateCallback), and live DRO scans are
        # only ever queried against them (queryAgainstLibrary), never inserted
        # into history or used for mapping-style loop closure. Every other mode
        # keeps the original insert-and-query-against-history behavior
        # (raplaceCallback), where self.entries only ever holds regular online
        # entries. mode_node fully restarts this node on every mode switch, so
        # self.entries is never a mix of the two — defaults to the original
        # behavior until a mode message actually arrives.
        self.mode_ = None
        mode_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.mode_sub_ = self.create_subscription(String, "/operational_mode", self.modeCallback, mode_qos)

        # Create a synchronous subscription with larger queue and allow_headerless=False for strict sync
        self.subs = []
        self.subs.append(message_filters.Subscriber(self, Image, "dro_local_map_image"))
        self.subs.append(message_filters.Subscriber(self, LocalMapInfo, "dro_local_map_info"))
        self.ts = message_filters.TimeSynchronizer(self.subs, 2)
        self.ts.registerCallback(self.raplaceCallback)

        # Pre-built library entries (e.g. map chunks from initial_pose_selector's
        # init_mode="auto"): inserted into history so a live scan can be matched
        # against them, but never themselves used as a query against history.
        # KEEP_ALL so a fast burst of chunks isn't truncated while this callback's
        # Radon transform (the slow part) works through the backlog.
        place_candidate_qos = QoSProfile(depth=10, history=HistoryPolicy.KEEP_ALL)
        self.place_candidate_sub = self.create_subscription(
            Image, "place_candidate", self.placeCandidateCallback, place_candidate_qos
        )

        # Odometry of the history entries, row i for self.entries[i]: distance travelled since the first
        # local map (along every local map, keyframe or not), timestamp, and pose
        self.cumulated_dists = []
        self.times = []
        self.odome_poses = []
        self.travelled = 0.0
        self.last_pose = None

        self.candidate_pub = self.create_publisher(LoopCandidate, "raplace_loop_candidate", 10)

        self.get_logger().info(
            f"RaPlace online node started. Subscribed to 'dro_local_map_image' and 'dro_odometry'. Publishing candidates on 'raplace_loop_candidate'."
        )
        if self.keyframe_dist > 0 or self.keyframe_angle > 0:
            self.get_logger().info(
                f"Keyframes every {self.keyframe_dist if self.keyframe_dist > 0 else 'inf'} m or "
                f"{np.rad2deg(self.keyframe_angle) if self.keyframe_angle > 0 else 'inf'} deg."
            )

    # Whether the local map at odom_pose (x, y, theta) is a keyframe: the first one, or far enough from the
    # previous keyframe in distance or heading (every one if both thresholds are disabled)
    def isKeyframe(self, odom_pose: np.ndarray) -> bool:
        if self.last_keyframe_pose is None or (self.keyframe_dist <= 0 and self.keyframe_angle <= 0):
            return True
        if self.keyframe_dist > 0 and np.linalg.norm(odom_pose[:2] - self.last_keyframe_pose[:2]) >= self.keyframe_dist:
            return True
        dtheta = np.arctan2(np.sin(odom_pose[2] - self.last_keyframe_pose[2]), np.cos(odom_pose[2] - self.last_keyframe_pose[2]))
        return self.keyframe_angle > 0 and abs(dtheta) >= self.keyframe_angle

    def modeCallback(self, msg: String):
        self.mode_ = msg.data
        self.get_logger().info(f"Operational mode set to '{self.mode_}'.")

    def timestampToFileName(self, timestamp_us: int) -> str:
        return os.path.join(self.output_dir, f"{timestamp_us}.png")


    @staticmethod
    def timestamp2us(msg: Image) -> int:
        return int(msg.header.stamp.sec) * 1_000_000 + int(msg.header.stamp.nanosec) // 1_000

    @staticmethod
    def fastDft(m_query: np.ndarray, m_item: np.ndarray) -> float:
        f_query = np.fft.fft(m_query, axis=0)
        f_item = np.fft.fft(m_item, axis=0)
        corrmap_2d = np.fft.ifft(f_query * np.conj(f_item), axis=0)
        corrmap = np.sum(corrmap_2d, axis=-1)
        maxval = np.max(corrmap)
        return float(np.real(maxval))

    # Matching descriptor of a sinofft (see DescriptorStore): conjugated rfft along the first axis
    @staticmethod
    def descriptor(sinofft: np.ndarray, dtype=np.complex64) -> np.ndarray:
        return np.conj(np.fft.rfft(sinofft, axis=0)).astype(dtype)

    # Same scores as fastDft(m_query, item) for a batch of items, given their descriptors (K, rows // 2 + 1,
    # cols): by linearity, the sum over the columns of the inverse FFTs is the inverse FFT of the sum over
    # the columns, so a single 1D inverse FFT per item is needed. The products of FFTs of real signals stay
    # Hermitian, so the inverse rfft of their first half gives the same (real) correlation
    @staticmethod
    def fastDftBatch(m_query: np.ndarray, items_rfft_conj: np.ndarray) -> np.ndarray:
        f_query = np.fft.rfft(m_query, axis=0).astype(items_rfft_conj.dtype)
        corrmap = np.fft.irfft(np.einsum('rc,krc->kr', f_query, items_rfft_conj), n=m_query.shape[0], axis=1)
        return np.max(corrmap, axis=1)

    # Best of the history entries candidate_ids for the query (the first one in case of equal scores), its
    # score, and the difference with the score of the query with itself
    def bestMatch(self, query_sinofft: np.ndarray, candidate_ids: np.ndarray):
        query_norm = (query_sinofft - np.mean(query_sinofft)) / (np.std(query_sinofft) + 1e-8)
        scores = self.fastDftBatch(query_norm, self.descriptors.get(candidate_ids))
        best = int(np.argmax(scores))
        # The self score only involves the query, so it keeps full precision
        self_score = float(self.fastDftBatch(query_norm, self.descriptor(query_norm, np.complex128)[np.newaxis])[0])
        return self.entries[candidate_ids[best]], float(scores[best]), abs(self_score - float(scores[best]))

    # Adds an entry to the history: its metadata, and the descriptor later queries are matched against
    def addEntry(self, timestamp_us: int, sinofft: np.ndarray) -> MapEntry:
        entry = MapEntry(index=len(self.entries), timestamp_us=timestamp_us,
                         image_path=self.timestampToFileName(timestamp_us))
        self.entries.append(entry)
        self.descriptors.append(self.descriptor(sinofft))
        return entry


    def computeSinofft(self, img_u8: np.ndarray) -> np.ndarray:
        if img_u8.shape[0] > self.max_img_size:
            scale_factor = self.max_img_size / img_u8.shape[0]
            new_width = int(img_u8.shape[1] * scale_factor)
            img_u8 = cv2.resize(img_u8, (new_width, self.max_img_size))
        elif img_u8.shape[1] > self.max_img_size:
            scale_factor = self.max_img_size / img_u8.shape[1]
            new_height = int(img_u8.shape[0] * scale_factor)
            img_u8 = cv2.resize(img_u8, (self.max_img_size, new_height))

        r = self.radon(img_u8)
        max_r = float(np.max(r))
        if max_r > 1e-8:
            r = r / max_r

        r = r.astype(np.float64)
        r = cv2.resize(
            r,
            (int(self.down_shape * r.shape[1]), int(self.down_shape * r.shape[0]))
        )

        sinofft = np.abs(np.fft.fft(r, axis=0))
        return sinofft[: sinofft.shape[0] // 2, :]

    def saveLocalMap(self, img_u8: np.ndarray, timestamp_us: int) -> str:
        file_path = self.timestampToFileName(timestamp_us)
        cv2.imwrite(file_path, img_u8)
        return file_path

    def findBestCandidate(self, query_entry: MapEntry, query_sinofft: np.ndarray, odom_pose: np.ndarray):
        # Only compare with entries that are sufficiently far in time and space.
        # self.entries only ever holds regular online entries when this is called
        # (see the class docstring comment in __init__) — no library-entry bypass
        # needed here any more.
        time_mask = np.array(self.times) < (query_entry.timestamp_us - self.min_time_diff * 1e6)
        if not np.any(time_mask):
            return None
        dists = np.linalg.norm(np.array(self.odome_poses)[:,:2] - odom_pose[:2], axis=1)
        travelled = self.cumulated_dists[-1] - np.array(self.cumulated_dists)
        space_mask = dists < (self.max_odom_drift * travelled + 50.0)
        travel_mask = travelled >= self.min_travel_dist
        valid_mask = time_mask & space_mask & travel_mask

        if not np.any(valid_mask):
            return None

        valid_ids = np.where(valid_mask)[0]
        return self.bestMatch(query_sinofft, valid_ids)

    def findBestLibraryMatch(self, query_sinofft: np.ndarray):
        # In localization mode, self.entries only ever holds place_candidate
        # library entries — no odometry, so no time/space gating applies or
        # makes sense; every entry is a valid candidate.
        if not self.entries:
            return None
        return self.bestMatch(query_sinofft, np.arange(len(self.entries)))



    def publishCandidate(self, query_entry: MapEntry, candidate_entry: MapEntry, score: float, min_dist: float, source_msg: Image):
        out = LoopCandidate()
        out.header = source_msg.header
        out.query_time = int(query_entry.timestamp_us)
        out.candidate_time = int(candidate_entry.timestamp_us)
        out.query_index = int(query_entry.index)
        out.candidate_index = int(candidate_entry.index)
        out.score = float(score)
        out.min_dist = float(min_dist)
        out.query_image_path = query_entry.image_path
        out.candidate_image_path = candidate_entry.image_path
        out.resolution = float(self.pix_res) if self.pix_res is not None else -1.0
        self.candidate_pub.publish(out)
        self.get_logger().info(
            f"Published candidate: query_idx={query_entry.index} candidate_idx={candidate_entry.index} "
            f"query_t={query_entry.timestamp_us} candidate_t={candidate_entry.timestamp_us} "
            f"score={score:.3f} min_dist={min_dist:.3f}"
        )

    def raplaceCallback(self, image_msg: Image, info_msg: LocalMapInfo):
        # Get the resolution of the local map from the first message
        if self.pix_res is None:
            self.pix_res = info_msg.resolution
            self.get_logger().info(f"Set pixel resolution to {self.pix_res} m/px based on the first received LocalMapInfo message.")

        image_np = np.frombuffer(image_msg.data, dtype=np.uint8).reshape((image_msg.height, image_msg.width))
        timestamp_us = self.timestamp2us(image_msg)

        if self.mode_ == "localization":
            self.queryAgainstLibrary(image_msg, image_np, timestamp_us)
            return

        # Distance travelled along the odometry, over every local map (keyframe or not)
        odom_pose = np.array([info_msg.x, info_msg.y, info_msg.theta])
        if self.last_pose is not None:
            self.travelled += float(np.linalg.norm(odom_pose[:2] - self.last_pose[:2]))
        self.last_pose = odom_pose

        # Only keyframes are added to the history and searched for loops
        if not self.isKeyframe(odom_pose):
            return
        self.last_keyframe_pose = odom_pose
        self.cumulated_dists.append(self.travelled)
        self.odome_poses.append(odom_pose)
        self.times.append(timestamp_us)

        # Add the new entry to the history (the sinofft itself is only needed for this query)
        sinofft = self.computeSinofft(image_np)
        map_entry = self.addEntry(timestamp_us, sinofft)

        # Save the local map image to disk
        self.saveLocalMap(image_np, timestamp_us)

        # Find the best candidate for loop closure and publish it if it exists
        best_match = self.findBestCandidate(map_entry, sinofft, odom_pose)
        if best_match is not None:
            best_entry, best_score, min_dist = best_match
            self.publishCandidate(map_entry, best_entry, best_score, min_dist, image_msg)

    def queryAgainstLibrary(self, image_msg: Image, image_np: np.ndarray, timestamp_us: int):
        # Transient query: never added to self.entries, so it never pollutes the
        # library and never gets matched against by a later query. Still saved to
        # disk under a real path — registration_node loads images by path, not
        # from the message itself.
        image_path = self.saveLocalMap(image_np, timestamp_us)
        query_entry = MapEntry(index=-1, timestamp_us=timestamp_us, image_path=image_path)

        best_match = self.findBestLibraryMatch(self.computeSinofft(image_np))
        if best_match is not None:
            best_entry, best_score, min_dist = best_match
            self.publishCandidate(query_entry, best_entry, best_score, min_dist, image_msg)
        else:
            self.get_logger().warning(
                "Live query received but the place_candidate library is empty "
                "(chunks not published/received yet?) — skipping."
            )

    def placeCandidateCallback(self, image_msg: Image):
        image_np = np.frombuffer(image_msg.data, dtype=np.uint8).reshape((image_msg.height, image_msg.width))
        timestamp_us = self.timestamp2us(image_msg)

        self.addEntry(timestamp_us, self.computeSinofft(image_np))

        self.saveLocalMap(image_np, timestamp_us)

        self.get_logger().info(f"Inserted place_candidate into history (library size={len(self.entries)}).")





def main(args=None):
    rclpy.init(args=args)
    node = RaplaceNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
