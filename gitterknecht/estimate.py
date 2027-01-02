"""Predicts time and memory needed to load scans, and measures the memory in use.

The cost depends on the points in the files and on the points that remain after averaging. The latter are
estimated from a sample. All constants are fitted to 14 loads of 11 scans (up to 133 million points) on a Ryzen 5 3600
with a SATA SSD. Most predictions were within 25 %.
"""
import ctypes
import multiprocessing
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import project

MAX_DRAWN = 3_000_000  # points per layer; editing and export always use all


@dataclass(frozen=True)
class Sample:
    total: int  # points in the files
    points: np.ndarray  # some of those that are not deleted, in world coordinates
    file: np.ndarray  # number of the file each one is from
    every: int  # one of this many points was taken
    fixed: int = 0  # points of a cloud that is loaded as it is


def sample(path, size):
    """Read up to about `size` points, spread over the scan."""
    frame_dir = Path(path) / "frame0"
    if not (frame_dir / "FrameCloud_0.dat").exists():
        n = int(np.fromfile(frame_dir / "cloud.bin", "<u4", 1)[0])
        return Sample(0, np.empty((0, 3)), np.empty(0, int), 1, n)
    counts = project.points_per_frame(frame_dir / "LaserInfo.dat")
    total = int(counts.sum())
    # Whole frames are quick to read, but points in a frame are close together. So read more frames and thin them out.
    frames = max(1, min(len(counts) // 200, total // (4 * size)))
    thin = max(1, round(total / frames / size))
    points, files = [np.empty((0, 3))], [np.empty(0, int)]
    for i in range(0, len(counts), frames):
        file, frame = divmod(i, project.FRAMES_PER_FILE)
        if frame < frames:  # first one in this file
            poses = project.read_poses(frame_dir, file)
            ends = np.cumsum(counts[file * project.FRAMES_PER_FILE:][:project.FRAMES_PER_FILE])
            if ends[-1]:  # an empty file, left by project.trim, cannot be mapped
                raw = np.memmap(frame_dir / f"FrameCloud_{file}.dat", "<f4", "r").reshape(-1, 3)
                weight_file = frame_dir / f"WeightFile_{file}.dat"
                weights = np.memmap(weight_file, "u1", "r") if weight_file.exists() else np.ones(len(raw), "u1")
        if counts[i] and np.isfinite(poses[frame]).all():
            part = slice(ends[frame] - counts[i] + i % thin, ends[frame], thin)
            p = raw[part][weights[part] > 0]
            p = p[np.isfinite(p).all(1)]
            points.append(p @ poses[frame, :9].reshape(3, 3) + poses[frame, 9:])
            files.append(np.full(len(p), file))
    return Sample(total, np.concatenate(points), np.concatenate(files), frames * thin)


def _sizes(s, voxel):
    """Estimated points of the scan (after averaging, after averaging each file, largest two files before that)."""
    if not len(s.points):
        return s.fixed, 0, 0
    # On a surface, 1/k of the points fill 1/k of the voxels if these are sqrt(k) times as wide.
    # Noise and curvature break this rule a little, which the exponents correct.
    key = project.voxel_keys(s.points, voxel * s.every ** 0.5)
    merged = len(np.unique(key)) * s.every ** 1.096
    per_file = len(np.unique(key * (s.file[-1] + 1) + s.file)) * s.every ** 1.05
    per_file = min(per_file, len(s.points) * s.every)
    return min(merged, per_file), per_file, np.sort(np.bincount(s.file))[-2:].sum() * s.every


def load_cost(s, voxel):
    """(seconds, peak bytes of the worker process, bytes that stay in use) for loading one scan."""
    merged, per_file, two_files = _sizes(s, voxel)
    seconds = 0.52 + 0.031e-6 * s.total + 0.2e-6 * len(s.points) * s.every + 0.11e-6 * per_file + 1.96e-6 * merged
    # What stays is points and normals, and the colors of the points that are drawn.
    return seconds, 190e6 + 132 * max(per_file, two_files), 24 * merged + 16 * min(merged, MAX_DRAWN)


def total_cost(samples, voxel):
    """(seconds per scan, peak bytes, bytes that stay in use) for loading scans one after another."""
    seconds, peak, kept = [], 0, 0
    for s in samples:
        time, memory, stays = load_cost(s, voxel)
        seconds.append(time)
        peak = max(peak, kept + memory)
        kept += stays
    return seconds, max(peak, kept), kept


class _Counters(ctypes.Structure):
    """PROCESS_MEMORY_COUNTERS_EX2 of Windows."""
    _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32), ("peak", ctypes.c_size_t),
                ("working_set", ctypes.c_size_t), ("other", ctypes.c_size_t * 7),
                ("private_working_set", ctypes.c_size_t), ("shared", ctypes.c_uint64)]


def used_ram():
    """Bytes of RAM that this process and its workers use now, as in the Task Manager."""
    if sys.platform != "win32":
        return 0  # shortcut: only Windows, read /proc/<pid>/smaps_rollup once Linux is supported
    get_info, total = ctypes.windll.kernel32.K32GetProcessMemoryInfo, 0
    for handle in -1, *(p.sentinel for p in multiprocessing.active_children()):  # -1 is this process
        # Windows before the end of 2023 only knows the shorter structure, without the private part.
        for size in ctypes.sizeof(_Counters), _Counters.private_working_set.offset:
            counters = _Counters(size=size)
            if get_info(ctypes.c_void_p(handle), ctypes.byref(counters), size):
                total += counters.private_working_set or counters.working_set
                break
    return total


def memory(size):
    return f"{size / 1e6:.0f} MB" if size < 1e9 else f"{size / 1e9:.1f} GB"


def duration(seconds):
    return f"{max(seconds, 1):.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"
