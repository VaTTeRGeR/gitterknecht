"""Reads EXScan Rigil project folders."""
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FRAMES_PER_FILE = 500
REJECTED = 65536  # flag of markers seen in 30 frames or fewer, mostly false detections and duplicates
STICKER = 5 / 3  # width of a whole marker, relative to the diameter of its white dot


def find_projects(folder):
    """The project folders in `folder` (a project, a group, or a folder of groups)."""
    folder = Path(folder)
    if (folder / "scan.proj").exists():
        return [folder]
    return sorted(p.parent for pattern in ("*/scan.proj", "*/*/scan.proj") for p in folder.glob(pattern)
                  if p.parent.suffix != ".part")  # incomplete copies, left by a crash


def size(project):
    """Bytes of all files of a scan."""
    return sum(p.stat().st_size for p in Path(project).rglob("*") if p.is_file())


def resolution(project):
    """Scan resolution in mm, as set on the scanner."""
    text = (Path(project) / "scan.proj").read_text(encoding="utf-8", errors="replace")
    m = re.search(r"<scanResolutionValue>([\d.]+)<", text)
    return float(m[1]) if m and float(m[1]) > 0 else 0.5


def points_per_frame(laser_info):
    """LaserInfo.dat holds, per frame, a line count k followed by k points-per-line counts."""
    a = np.fromfile(laser_info, "<i4").tolist()
    counts, i = [], 0
    while i < len(a):
        k = a[i]
        if k <= 0 or i + 1 + k > len(a):
            raise ValueError(f"{laser_info}: damaged at entry {i}")
        counts.append(sum(a[i + 1:i + 1 + k]))
        i += 1 + k
    return np.array(counts)


def voxel_keys(points, voxel):
    """A number per point that is the same for all points in a voxel."""
    cell = np.floor(points / voxel).astype(np.int64)
    cell -= cell.min(0)
    size = cell.max(0) + 1
    return (cell[:, 0] * size[1] + cell[:, 1]) * size[2] + cell[:, 2]


def voxel_average(points, normals, voxel):
    """One averaged point and summed normal per occupied voxel."""
    key = voxel_keys(points, voxel)
    order = np.argsort(key)
    first = np.flatnonzero(np.diff(key[order], prepend=-1))
    n = np.diff(first, append=len(key))[:, None]
    return ((np.add.reduceat(points[order], first, dtype=np.float64) / n).astype(np.float32),
            np.add.reduceat(normals[order], first, dtype=np.float64).astype(np.float32))


def read_poses(frame_dir, i):
    """The poses of the frames in file i: 12 numbers each, the rotation column by column, then the position."""
    # The PC software writes optimised poses to opt/; a scan fresh from the device has none.
    pose_file = frame_dir / "opt" / f"RtOptFile_{i}.dat"
    if not pose_file.exists():
        pose_file = frame_dir / f"RtFile_{i}.dat"
    return np.fromfile(pose_file, "<f8").reshape(-1, 12)


def _world_points(frame_dir, i, counts, voxel):
    points = np.fromfile(frame_dir / f"FrameCloud_{i}.dat", "<f4").reshape(-1, 3)
    if counts.sum() != len(points):
        raise ValueError(f"{frame_dir}: FrameCloud_{i}.dat does not match LaserInfo.dat")
    pose = read_poses(frame_dir, i)
    frame = np.repeat(np.arange(len(counts)), counts)
    keep = np.isfinite(pose).all(1)[frame] & np.isfinite(points).all(1)  # one NaN would upset all `voxel_keys`
    weight_file = frame_dir / f"WeightFile_{i}.dat"
    if weight_file.exists():  # 0 marks background and deleted points
        keep &= np.fromfile(weight_file, "u1") > 0
    points, frame = points[keep], frame[keep]
    if not len(points):
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32)
    # Rotations are stored column by column, hence "ijk" with the point on j.
    world = np.einsum("ij,ijk->ik", points, pose[:, :9].reshape(-1, 3, 3)[frame]) + pose[frame, 9:]
    to_scanner = pose[frame, 9:] - world
    to_scanner /= np.linalg.norm(to_scanner, axis=1, keepdims=True)
    return voxel_average(world, to_scanner, voxel)


def trim(project):
    """Remove the points marked as background or deleted from the files of a laser scan, for good."""
    frame_dir = Path(project) / "frame0"
    n_files = len(list(frame_dir.glob("FrameCloud_*.dat")))
    if not n_files:  # white-light scans have weights for pixels, not points
        return
    info = np.fromfile(frame_dir / "LaserInfo.dat", "<i4")
    points_per_frame(frame_dir / "LaserInfo.dat")  # raises an error if damaged
    is_line, frame_starts, i = np.ones(len(info), bool), [], 0
    while i < len(info):
        frame_starts.append(i)
        i += 1 + int(info[i])
    is_line[frame_starts] = False
    lines = info[is_line]  # points on each line
    file = np.repeat(np.arange(len(frame_starts)) // FRAMES_PER_FILE, info[frame_starts])  # of each line
    for i in range(n_files):
        cloud_file, weight_file = frame_dir / f"FrameCloud_{i}.dat", frame_dir / f"WeightFile_{i}.dat"
        if not weight_file.exists():
            continue
        points = np.fromfile(cloud_file, "<f4").reshape(-1, 3)
        weights = np.fromfile(weight_file, "u1")
        counts = lines[file == i]
        if not counts.sum() == len(points) == len(weights):
            raise ValueError(f"{frame_dir}: FrameCloud_{i}.dat does not match LaserInfo.dat or WeightFile_{i}.dat")
        keep = weights > 0
        lines[file == i] = np.bincount(np.repeat(np.arange(len(counts)), counts)[keep], minlength=len(counts))
        points[keep].tofile(cloud_file)
        weights[keep].tofile(weight_file)
    info[is_line] = lines
    info.tofile(frame_dir / "LaserInfo.dat")


def read_vendor_cloud(path):
    """cloud.bin: u32 count, u32 has_color, then xyz, normals and (optional) rgb as float32."""
    n = int(np.fromfile(path, "<u4", 1)[0])
    a = np.fromfile(path, "<f4", 6 * n, offset=8).reshape(2, n, 3)
    keep = np.isfinite(a[0]).all(1)
    return a[0][keep], a[1][keep]


def read_markers(project):
    """The reference markers of a scan: position, unit normal towards the scanner and diameter in each row."""
    path = Path(project) / "frame0" / "marker.bin"
    if not path.exists():
        return np.empty((0, 7))
    data = path.read_bytes()
    n = int.from_bytes(data[:4], "little")
    if len(data) not in (4 + 60 * n, 4 + 72 * n):
        raise ValueError(f"{path}: damaged")
    a = np.frombuffer(data, "<f8", 7 * n, 4)
    markers = np.column_stack((a[:3 * n].reshape(-1, 3), a[3 * n:6 * n].reshape(-1, 3), a[6 * n:]))
    if len(data) == 4 + 72 * n:  # the shorter files hold only accepted markers
        markers = markers[np.frombuffer(data, "<i4", n, 4 + 60 * n) != REJECTED]
    return markers


def load_raw(project, voxel):
    """(points in mm, directions towards the scanner) of a scan, one point per voxel.

    White-light scans hold depth images instead of points; for those this returns
    the cloud and normals computed by the scanner or the vendor software.
    """
    frame_dir = Path(project) / "frame0"
    n_files = len(list(frame_dir.glob("FrameCloud_*.dat")))
    if not n_files:
        if not (frame_dir / "cloud.bin").exists():
            raise ValueError(f"{project}: contains no point data")
        return read_vendor_cloud(frame_dir / "cloud.bin")
    counts = points_per_frame(frame_dir / "LaserInfo.dat")
    # Only two at a time, to limit memory use.
    with ThreadPoolExecutor(2) as pool:
        parts = list(pool.map(
            lambda i: _world_points(frame_dir, i, counts[i * FRAMES_PER_FILE:(i + 1) * FRAMES_PER_FILE], voxel),
            range(n_files)))
    points, normals = (np.concatenate(x) for x in zip(*parts))
    if not len(points):
        raise ValueError(f"{project}: all points are marked as deleted or invalid")
    return voxel_average(points, normals, voxel)
