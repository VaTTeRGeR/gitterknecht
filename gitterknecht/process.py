"""Point cloud processing. Plain arrays in and out, so the GUI can run it in another process."""
import os
import shutil
import sys
from contextlib import suppress

import numpy as np
import open3d as o3d

from . import project

CLOUD_FORMATS = ("ply", "xyz")
MESH_FORMATS = ("stl", "ply", "obj")

if sys.stdout is None:  # under pythonw, where every warning Open3D prints would raise an error instead
    sys.stdout = open(os.devnull, "w")


def _cloud(points, normals=None):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points, np.float64)))
    if normals is not None:
        pc.normals = o3d.utility.Vector3dVector(np.asarray(normals, np.float64))
    return pc


def _arrays(pc):
    return np.asarray(pc.points, np.float32), np.asarray(pc.normals, np.float32)


def load(path, voxel):
    """Load a scan as (points, unit normals), without stray points."""
    pc = _cloud(*project.load_raw(path, voxel))
    # Existing normals (towards the scanner) decide which way the estimated ones point.
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(5 * voxel, 30))
    pc, _ = pc.remove_statistical_outlier(20, 2.0)
    if not len(pc.points):  # e.g. an empty cloud.bin; a layer without points cannot be drawn
        raise ValueError(f"{path}: contains no usable points")
    return _arrays(pc)


def point_spacing(points):
    """Typical distance between neighboring points of a surface, 0 if there are too few to tell. Takes about 20 ms.

    The voxel size does not tell it for white-light scans and thinned out clouds.
    """
    if len(points) < 9:
        return 0
    some = o3d.core.Tensor(np.ascontiguousarray(points[::len(points) // 20_000 + 1]))
    search = o3d.core.nns.NearestNeighborSearch(some)
    search.knn_index()
    squared = np.median(search.knn_search(some, 9)[1].numpy()[:, 8])  # a circle of this radius holds 8 neighbors
    return float(np.sqrt(np.pi * squared / 8 * len(some) / len(points)))


def merge(clouds, voxel):
    points, normals = (np.concatenate(x) for x in zip(*clouds))
    points, normals = project.voxel_average(points, normals, voxel)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    return points, normals


def resample(clouds, spacing):
    """One cloud with about one point per `spacing` mm, for faster meshing. Returns (points, unit normals).

    Each point is moved along its normal to the median height of the surface around it. Unlike an average,
    the median hardly follows noise that lies on one side of the surface.
    """
    points, normals = (np.concatenate(x) for x in zip(*clouds))
    chosen = np.unique(project.voxel_keys(points, spacing), return_index=True)[1]
    tensor = o3d.core.Tensor
    search = o3d.core.nns.NearestNeighborSearch(tensor(points))
    search.knn_index()
    squared = search.knn_search(tensor(points[::len(points) // 10_000 + 1]), 2)[1].numpy()[:, 1]
    # White-light scans are coarser than their voxel size says, so `spacing` may be too small to find neighbors.
    # shortcut: one radius for all points, make it local if small coarse parts of merged clouds get lost
    radius = max(spacing, 2.5 * np.percentile(squared, 90) ** 0.5)
    search.hybrid_index(radius)
    parts = []
    for part in np.array_split(chosen, len(chosen) // 100_000 + 1):  # to limit memory use
        near = search.hybrid_search(tensor(points[part]), radius, 48)[0].numpy()  # -1 where there are fewer
        p, n = points[part], normals[part]
        cosine = (n[:, None] * normals[near]).sum(2)
        same_side = (near >= 0) & (cosine > 0.7)  # not the other side of a thin part or an edge
        # Using both normals cancels out the curvature; with one, round parts would shrink.
        height = ((points[near] - p[:, None]) * (n[:, None] + normals[near])).sum(2) / np.maximum(1 + cosine, 1)
        height[~same_side] = np.inf
        height.sort(1)
        count, row = same_side.sum(1), np.arange(len(part))
        median = (height[row, (count - 1) // 2] + height[row, count // 2]) / 2
        keep = count > 3  # itself and three others, otherwise it is a stray point
        parts.append(((p + median[:, None] * n)[keep], n[keep]))
    points, normals = (np.concatenate(x) for x in zip(*parts))
    if not len(points):
        raise ValueError("Too few points to resample.")
    return points.astype(np.float32), normals


def _icp(moving, fixed, distance, transform):
    """Improve a rough transform. Matches position and surface direction together.

    By position alone, the outside of a thin part would be pulled onto its inside.
    """
    def features(pc):
        return o3d.core.Tensor(np.hstack((pc.points, distance * np.asarray(pc.normals))).astype(np.float32))

    search = o3d.core.nns.NearestNeighborSearch(features(fixed))
    search.knn_index()
    estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    for _ in range(60):
        moved = o3d.geometry.PointCloud(moving).transform(transform)
        nearest, squared = (x.numpy()[:, 0] for x in search.knn_search(features(moved), 1))
        near = np.flatnonzero(squared < distance ** 2)
        if len(near) < 10:
            break
        pairs = o3d.utility.Vector2iVector(np.column_stack((near, nearest[near])).astype(np.int32))
        change = estimation.compute_transformation(moved, fixed, pairs)
        transform = change @ transform
        if np.abs(change - np.eye(4)).max() < 1e-4:
            break
    return transform


def align(moving, fixed, voxel, search=True):
    """Find the 4x4 transform that puts `moving` onto `fixed`. Returns (transform, overlap 0..1).

    Without `search`, `moving` must already be roughly in place.
    """
    moving, fixed = _cloud(*moving), _cloud(*fixed)
    size = np.linalg.norm(moving.get_axis_aligned_bounding_box().get_extent())
    coarse = max(size / 60, 2 * voxel)

    def features(pc):
        pc = pc.voxel_down_sample(coarse)
        return pc, o3d.pipelines.registration.compute_fpfh_feature(
            pc, o3d.geometry.KDTreeSearchParamHybrid(5 * coarse, 100))

    reg = o3d.pipelines.registration
    sizes = (coarse, coarse / 3, max(coarse / 10, voxel))
    if search:
        (m, mf), (f, ff) = features(moving), features(fixed)
    else:
        sizes = (2 * coarse, *sizes)  # placed by hand, so less exact than the search
    steps = [(step, moving.voxel_down_sample(step), fixed.voxel_down_sample(step)) for step in sizes]

    def find():
        return reg.registration_ransac_based_on_feature_matching(
            m, f, mf, ff, True, 1.5 * coarse, reg.TransformationEstimationPointToPoint(False), 3,
            [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(1.5 * coarse),
             reg.CorrespondenceCheckerBasedOnNormal(0.7)],
            reg.RANSACConvergenceCriteria(1_000_000, 0.999)).transformation

    def attempt(transform):
        for step, a, b in steps:
            transform = _icp(a, b, 1.5 * step, transform)
        result = reg.evaluate_registration(a, b, 1.5 * step, transform)
        # Count only points whose surfaces face the same way. Otherwise the front of a thin part
        # laid onto its back would look like a perfect match.
        pairs = np.asarray(result.correspondence_set).reshape(-1, 2)
        na = np.asarray(a.normals)[pairs[:, 0]] @ transform[:3, :3].T
        agree = (na * np.asarray(b.normals)[pairs[:, 1]]).sum(1) > 0.7
        return agree.sum() / len(a.points), np.array(transform)

    # The coarse search is random and can settle on a wrong pose, so keep the best of several.
    starts = (find() for _ in range(6)) if search else [np.eye(4)]
    overlap, transform = max((attempt(start) for start in starts), key=lambda r: r[0])
    return transform, float(overlap)


def align_to(moving, fixed_clouds, voxel, search=True):
    # One at a time: shape features near the seams of a merged cloud match neither scan.
    return max((align(moving, fixed, voxel, search) for fixed in fixed_clouds), key=lambda r: r[1])


def _distinct(markers):
    """Mask without the markers that are listed again, up to about 1 mm away, or in another scan of a merged cloud."""
    near = np.linalg.norm(markers[:, None, :3] - markers[:, :3], axis=2) < markers[:, 6] / 2
    near &= markers[:, 3:6] @ markers[:, 3:6].T > 0  # not on the other side of a thin part
    return ~np.triu(near, 1).any(0)


def _marker_pairs(markers, first, second):
    """What two markers look like together, wherever they are: distance and three cosines between line and normals."""
    line = markers[second, :3] - markers[first, :3]
    distance = np.linalg.norm(line, axis=1)
    line /= np.maximum(distance, 1e-9)[:, None]
    a, b = markers[first, 3:6], markers[second, 3:6]
    return np.column_stack((distance, (a * line).sum(1), (b * line).sum(1), (a * b).sum(1)))


def _fit_markers(a, b, weight):
    """The rigid transforms (rotations for points in rows, shifts) that fit the rows of `a` best to those of `b`.

    Both have positions and scaled normals in 6 columns, for each of many transforms.
    """
    weight = (weight / np.maximum(weight.sum(1, keepdims=True), 1e-9))[:, :, None]
    center_a, center_b = ((weight * x[:, :, :3]).sum(1, keepdims=True) for x in (a, b))
    u, _, v = np.linalg.svd((weight * (a[:, :, :3] - center_a)).transpose(0, 2, 1) @ (b[:, :, :3] - center_b)
                            + (weight * a[:, :, 3:]).transpose(0, 2, 1) @ b[:, :, 3:])
    u[:, :, 2] *= np.sign(np.linalg.det(u @ v))[:, None]  # no mirror images
    return u @ v, center_b - center_a @ u @ v


def align_markers(moving, fixed):
    """Find the 4x4 transform that puts the markers `moving` onto `fixed`. Returns (transform, number that match).

    Each marker scores exp(-e² / 2) with the marker it fits best, where e combines the errors in position, direction
    and size. So exact matches count most, and how far off the others are makes no difference, e.g. those on the
    table when the part was turned between the scans.
    """
    def features(markers):  # all in mm: 0.5 mm count as much as 10° or 10 % of the diameter
        return np.hstack((markers[:, :3], 3 * markers[:, 3:6], 5 * np.log(np.maximum(markers[:, 6:7], 1e-9))))

    def nearest(rotation, shift):
        """For each transform and moving marker, the squared error and index of the best match."""
        moved = np.concatenate((a[:, :3] @ rotation + shift, a[:, 3:6] @ rotation,
                                np.broadcast_to(a[:, 6:], (len(rotation), len(a), 1))), 2)
        index, squared = search.knn_search(o3d.core.Tensor(moved.reshape(-1, 7).astype(np.float32)), 1)
        return squared.numpy().reshape(moved.shape[:2]), index.numpy().reshape(moved.shape[:2])

    moving, fixed = moving[:, :7], fixed[:, :7]  # without the columns that the app adds
    moving = moving[_distinct(moving)]
    if min(len(moving), len(fixed)) < 2:
        return np.eye(4), 0
    center = fixed[:, :3].mean(0)  # small numbers are more exact
    a, b = features(moving), features(fixed - np.r_[center, 0, 0, 0, 0])
    search = o3d.core.nns.NearestNeighborSearch(o3d.core.Tensor(b.astype(np.float32)))
    search.knn_index()
    # Two markers with their normals define a transform, so try all pairs that look alike.
    single = np.flatnonzero(_distinct(fixed))
    first, second = (single[x] for x in np.nonzero(~np.eye(len(single), dtype=bool)))
    pairs = _marker_pairs(fixed, first, second)
    order = pairs[:, 0].argsort()
    first, second, pairs = first[order], second[order], pairs[order]
    i, k = np.random.default_rng(0).permutation(np.column_stack(np.triu_indices(len(moving), 1))).T
    own = _marker_pairs(moving, i, k)
    starts, ends = np.searchsorted(pairs[:, 0], own[:, 0] + [[-1], [1]])
    found, count = [], 0
    for pair, start, end in zip(range(len(own)), starts, ends):
        alike = (np.abs(pairs[start:end, 1:] - own[pair, 1:]) < 0.2).all(1)
        alike &= np.abs(b[first[start:end], 6] - a[i[pair], 6]) < 1
        alike &= np.abs(b[second[start:end], 6] - a[k[pair], 6]) < 1
        match = start + np.flatnonzero(alike)
        found.append(np.column_stack((np.full(len(match), i[pair]), np.full(len(match), k[pair]),
                                      first[match], second[match])))
        count += len(match)
        if count > 100_000:  # shortcut: a random part of the pairs, raise it if few common ones among many are missed
            break
    found = np.concatenate(found)
    if not count:
        return np.eye(4), 0
    rotation, shift = _fit_markers(a[found[:, :2], :6], b[found[:, 2:], :6], np.ones((count, 2)))
    # The normals are not exact, so markers far from the pair are off at first. Hence start with a wide tolerance.
    score = np.concatenate([np.exp(-nearest(rotation[x], shift[x])[0] / (2 * 2 ** 2)).sum(1)
                            for x in np.array_split(np.arange(count), count // 1000 + 1)])
    best = score.argsort()[-200:]
    rotation, shift = rotation[best], shift[best]
    for tolerance in (2, 2, 1, 1, 0.5, 0.5, 0.5, 0.5):
        squared, index = nearest(rotation, shift)
        rotation, shift = _fit_markers(np.broadcast_to(a[:, :6], (len(best), len(a), 6)), b[index, :6],
                                       np.exp(-squared / (2 * tolerance ** 2)))
    squared = nearest(rotation, shift)[0]
    best = np.exp(-squared / (2 * 0.5 ** 2)).sum(1).argmax()
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation[best].T, shift[best, 0] + center
    return transform, int((squared[best] < 1).sum())


def _border(triangles):
    """The edges (from, to) that belong to only one triangle."""
    edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])).astype(np.int64)
    size = edges.max(initial=0) + 1
    return edges[~np.isin(edges[:, 0] * size + edges[:, 1], edges[:, 1] * size + edges[:, 0])]


def _loose(surface, far, pieces):
    """Which triangles belong to pieces with less than `pieces` percent of the largest one's area, without `far`."""
    triangles = np.asarray(surface.triangles)
    scanned = o3d.geometry.TriangleMesh(surface.vertices, o3d.utility.Vector3iVector(triangles[~far]))
    label, _, area = (np.asarray(x) for x in scanned.cluster_connected_triangles())
    result = np.zeros(len(triangles), bool)
    result[~far] = (area < pieces / 100 * area.max(initial=0))[label]
    return result


def _gaps(surface, far, holes):
    """Which of the `far` triangles span a gap in the scan that is at most `holes` mm wide."""
    vertices, triangles = np.asarray(surface.vertices), np.asarray(surface.triangles)
    patches = o3d.geometry.TriangleMesh(surface.vertices, o3d.utility.Vector3iVector(triangles[far]))
    label = np.asarray(patches.cluster_connected_triangles()[0])
    low = np.full((label.max(initial=-1) + 1, 3), np.inf)
    high = -low
    for corner in triangles[far].T:
        np.minimum.at(low, label, vertices[corner])
        np.maximum.at(high, label, vertices[corner])
    fits = (high - low).max(1) <= holes
    # Around an open side the surface flares out until it ends somewhere; that closes nothing.
    fits[label[np.isin(triangles[far], _border(triangles)).any(1)]] = False
    # Without contact to the scan, it is the surface around a loose piece.
    fits &= np.isin(np.arange(len(fits)), label[np.isin(triangles[far], triangles[~far]).any(1)])
    result = np.zeros(len(triangles), bool)
    result[far] = fits[label]
    return result


def _close(surface, holes):
    """Close the remaining holes up to `holes` mm wide with triangles around their center."""
    # Where the surface touches itself, the outline of a hole would be ambiguous. Removing can create new such places.
    for _ in range(20):
        bad = np.zeros(len(surface.vertices), bool)
        bad[np.asarray(surface.get_non_manifold_vertices(), np.int64)] = True
        bad[np.asarray(surface.get_non_manifold_edges(True), np.int64).ravel()] = True
        if not bad.any():
            break
        surface.remove_triangles_by_mask(bad[np.asarray(surface.triangles)].any(1))
    vertices, triangles = np.asarray(surface.vertices), np.asarray(surface.triangles)
    following, centers, fans = dict(_border(triangles).tolist()), [], []
    while following:
        start, corner = following.popitem()
        loop = [start]
        while corner is not None and corner != start:
            loop.append(corner)
            corner = following.pop(corner, None)
        # shortcut: strongly curved outlines get a crude or overlapping lid, triangulate properly if that matters
        if corner == start and np.ptp(vertices[loop], axis=0).max() <= holes:
            center = np.full(len(loop), len(vertices) + len(centers))
            fans.append(np.column_stack((np.roll(loop, -1), loop, center)))
            centers.append(vertices[loop].mean(0))
    if fans:
        surface.vertices = o3d.utility.Vector3dVector(np.vstack((vertices, centers)))
        surface.triangles = o3d.utility.Vector3iVector(np.vstack((triangles, *fans)).astype(np.int32))


def _sectors(flat, values):
    """The median value in each of 12 sectors around the origin, without those that have too few points."""
    sector = ((np.arctan2(flat[:, 1], flat[:, 0]) / (2 * np.pi) + 0.5) * 12).astype(int) % 12
    return np.array([np.median(values[sector == i]) for i in range(12) if (sector == i).sum() > 2])


def _extrude(flat, height, radius):
    """Continue the surface around a disk straight across it, along the direction that fits best.

    Returns a function (x and y in rows) -> height, or None if no direction fits. Each line across the disk blends
    the heights at its two ends on the rim, so it needs no distinction between convex and concave places.
    """
    angle = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    rim = []
    for center in radius * np.column_stack((np.cos(angle), np.sin(angle))):
        near = np.linalg.norm(flat - center, axis=1) < 1.8
        if near.sum() < 6:  # the edge of the part, or a hole
            return None
        plane = np.column_stack((np.ones(near.sum()), flat[near] - center))
        h = height[near]
        off = np.abs(h - plane @ np.linalg.lstsq(plane, h, rcond=None)[0])
        fits = off <= max(3 * np.median(off), 0.05)
        rim.append(np.linalg.lstsq(plane[fits], h[fits], rcond=None)[0][0])

    def ends(across, along):
        """Half the length of the lines at `across`, and the heights at their two ends."""
        half = np.sqrt(np.maximum(radius ** 2 - across ** 2, 1e-6))
        turn = np.arctan2(across, half)
        return half, *(np.interp(x, angle, rim, period=2 * np.pi) for x in (along + np.pi - turn, along + turn))

    def misfit(along):
        """How much the lines differ in slope, as a height in mm."""
        half, start, end = ends(np.linspace(-0.85, 0.85, 40) * radius, along)
        rise = end - start
        return np.sqrt(np.mean((rise - half * (half @ rise) / (half @ half)) ** 2))

    error, along = min((misfit(x), x) for x in np.linspace(0, np.pi, 90, endpoint=False))
    if error > 0.1:
        return None

    def fill(xy):
        cos, sin = np.cos(along), np.sin(along)
        half, start, end = ends(xy @ [-sin, cos], along)
        part = np.clip((xy @ [cos, sin] / half + 1) / 2, 0, 1)
        return start + (end - start) * part

    return fill


def _patch(points, normals, kept, marker, radius, voxel):
    """(points, normals) of a surface under a marker, fitted to the `kept` ones of the points in a ring around it.
    None if there are too few or they do not fit the marker."""
    normal = marker[3:6]
    axes = np.linalg.svd(normal[None])[2][1:]  # two directions along the marker
    offset = points - marker[:3]
    flat, height = offset @ axes.T, offset @ normal
    aside = np.linalg.norm(flat, axis=1)
    surface = (normals @ normal > 0.7) & (np.abs(height) < radius / 2)
    ring = surface & kept & (aside > radius)
    if ring.sum() < 30:
        return None

    def terms(x, y):
        return np.column_stack((np.ones(len(x)), x, y, x * x, x * y, y * y))

    a, h = terms(*flat[ring].T), height[ring]
    fits = np.ones(len(h), bool)
    for _ in range(5):  # leaves out edges and other details in the ring
        c = np.linalg.lstsq(a[fits], h[fits], rcond=None)[0]
        error = np.abs(h - a @ c)
        fits = error <= max(4 * np.median(error), 0.02)
    if abs(c[0]) > 1:  # mm; a marker is only about 0.2 mm thick
        return None

    def fill(xy):
        return terms(*xy.T) @ c

    # The scan of the black ring shows the shape of the part below: it is about 0.2 mm higher everywhere.
    dot = marker[6] / 2
    facing = normals @ normal
    sticker = (aside > dot + 0.3) & (aside < project.STICKER * dot - 0.4) & (facing > 0.5) & (np.abs(height) < 3)
    rim = kept & (aside > radius) & (aside < radius + 0.8) & (facing > 0.5) & (np.abs(height) < 4)

    def unevenness(fill):
        gap = _sectors(flat[sticker], height[sticker] - fill(flat[sticker]))
        return np.abs(gap - np.median(gap)).max() if len(gap) > 3 else 0

    step = np.abs(_sectors(flat[rim], height[rim] - fill(flat[rim]))).max(initial=0)
    # shortcut: limits found with one part and 6 mm markers, refit them if good fills change or bad ones stay
    if min(unevenness(fill), step) > 0.1:  # mm; the surface bends too sharply for the fit
        around = kept & (aside > radius) & (facing > 0.2)
        extruded = _extrude(flat[around], height[around], radius)
        if extruded and unevenness(extruded) < unevenness(fill):
            fill, surface = extruded, around
    steps = np.arange(-radius, radius + voxel, voxel)
    grid = np.stack(np.meshgrid(steps, steps), -1).reshape(-1, 2)
    grid = grid[np.linalg.norm(grid, axis=1) <= radius]
    # Not beyond the edge of the part
    # shortcut: uses the convex outline of the scan, so a notch or bore that reaches under the margin is filled there
    angle = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    directions = np.stack((np.cos(angle), np.sin(angle)))
    grid = grid[(grid @ directions <= (flat[surface] @ directions).max(0)).all(1)]
    slope = np.column_stack([(fill(grid + d) - fill(grid - d)) / voxel for d in np.eye(2) * voxel / 2])
    n = normal - slope @ axes
    return (marker[:3] + grid @ axes + np.outer(fill(grid), normal),
            n / np.linalg.norm(n, axis=1, keepdims=True))


def cut_markers(clouds, voxel, markers, front, back, expand):
    """All clouds as one, with a smooth surface instead of the points on and under the markers: `front` mm in front of
    their front face to `back` mm behind it, and up to `expand` mm beyond their edge.

    Left empty, `mesh` would close these places with a dome and a raised rim.
    """
    points, normals = merge(clouds, voxel)
    tree = o3d.geometry.KDTreeFlann(_cloud(points))
    keep = np.ones(len(points), bool)
    radii = project.STICKER * markers[:, 6] / 2 + expand
    for marker, radius in zip(markers, radii):
        position, normal = marker[:3], marker[3:6]
        near = np.asarray(tree.search_radius_vector_3d(position, np.hypot(radius, max(front, back)))[1], np.int64)
        offset = points[near] - position
        height = offset @ normal
        aside = np.linalg.norm(offset - np.outer(height, normal), axis=1)
        same_side = normals[near] @ normal > 0  # not the other side of a thin part
        keep[near[(height >= -back) & (height <= front) & (aside <= radius) & same_side]] = False
    if not keep.any():
        raise ValueError("No points are left without the marker geometry.")
    patches, filled = [], np.empty((0, 6))
    for marker, radius in zip(markers, radii):  # only now, as the ring around one marker can touch another
        # The same marker is often listed more than once, up to 0.5 mm apart. Two different fills must not mix.
        if ((np.linalg.norm(filled[:, :3] - marker[:3], axis=1) < 1) & (filled[:, 3:] @ marker[3:6] > 0.9)).any():
            continue
        near = np.asarray(tree.search_radius_vector_3d(marker[:3], radius + 3)[1], np.int64)
        patch = _patch(points[near], normals[near], keep[near], marker, radius, voxel)
        if patch:
            patches.append(patch)
            filled = np.vstack((filled, marker[:6]))
    points, normals = points[keep], normals[keep]
    if patches:
        patches = merge(patches, voxel)  # neighboring ones can overlap
        points, normals = (np.concatenate(x).astype(np.float32) for x in zip((points, normals), patches))
    return points, normals


def mesh_clouds(clouds, voxel, holes, pieces=0):
    return mesh(*merge(clouds, voxel), voxel, holes, pieces)


def mesh(points, normals, voxel, holes=0, pieces=0):
    """Surface as (vertices, triangles, vertex normals). Areas without scan data stay open if wider than `holes` mm.

    Loose pieces are left out if their area is below `pieces` percent of the largest one's.
    """
    pc = _cloud(points, normals)
    extent = pc.get_axis_aligned_bounding_box().get_max_extent()
    # shortcut: depth 11 caps detail at extent/2048, raise if large parts need finer meshes and RAM allows
    depth = int(np.clip(np.round(np.log2(1.1 * extent / voxel)), 5, 11))
    surface, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth)
    # White-light scans are coarser than their voxel size says.
    # shortcut: one spacing for all points, make it local if merged fine and coarse scans get holes in the coarse part
    spacing = max(voxel, np.median(pc.compute_nearest_neighbor_distance()))
    vertices = o3d.geometry.PointCloud(surface.vertices)
    far = np.asarray(vertices.compute_point_cloud_distance(pc)) > 4 * spacing
    far = far[np.asarray(surface.triangles)].any(1)
    loose = _loose(surface, far, pieces) if pieces else np.zeros_like(far)
    scanned = ~far
    far |= loose
    if holes:
        far &= ~_gaps(surface, far, holes)
        if (loose & ~far).any():  # A closed hole bulges out to a loose piece, so start again without its points.
            triangles = np.asarray(surface.triangles)
            corners = np.unique(triangles[scanned])
            search = o3d.core.nns.NearestNeighborSearch(
                o3d.core.Tensor(np.asarray(surface.vertices)[corners].astype(np.float32)))
            search.knn_index()
            nearest = search.knn_search(o3d.core.Tensor(np.asarray(points, np.float32)), 1)[0].numpy()[:, 0]
            keep = ~np.isin(corners[nearest], triangles[loose])
            return mesh(points[keep], normals[keep], voxel, holes)
    surface.remove_triangles_by_mask(far)
    surface.remove_degenerate_triangles()
    if holes:
        _close(surface, holes)
    surface.remove_unreferenced_vertices()
    surface.compute_vertex_normals()
    return (np.asarray(surface.vertices, np.float32), np.asarray(surface.triangles, np.int32),
            np.asarray(surface.vertex_normals, np.float32))


def _sum_by(index, values, size):
    return np.stack([np.bincount(index, column, size) for column in values.T], 1).astype(np.float32)


def _triangle_normals(vertices, triangles):
    a, b, c = (vertices[corner] for corner in triangles.T)
    normals = np.cross(b - a, c - a)
    area = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(area, 1e-12), area


def smooth(vertices, triangles):
    """Remove scanner noise from a mesh, but keep its edges. Returns (vertices, vertex normals).

    The noise is about 0.015 mm high and 0.3 to 3 mm long, so several triangles wide, and tilts the triangles by
    5 to 12 degrees. So average the triangle normals over that length, but only with neighbors that are tilted
    little more than that, then move the vertices to fit the new normals. Neighbors are found along the surface,
    so the two sides of a thin part do not mix.
    """
    length, tilt = 0.7, np.radians(16)  # mm; larger values smooth more, but blur small details
    v = vertices.astype(np.float32)
    corners = triangles.T.ravel()
    uses = np.maximum(np.bincount(corners, minlength=len(v)), 1)[:, None].astype(np.float32)
    # Triangles that share an edge
    edges = np.sort(np.concatenate((triangles[:, :2], triangles[:, 1:], triangles[:, ::2])), 1).astype(np.int64)
    edges = edges[:, 0] * len(v) + edges[:, 1]
    order = np.argsort(edges)
    same = np.diff(edges[order]) == 0
    order %= len(triangles)
    left, right = order[:-1][same], order[1:][same]
    del edges, order, same

    size = np.median(np.linalg.norm(v[triangles[:, 0]] - v[triangles[:, 1]], axis=1))
    steps = int(np.clip(2 * (length / size) ** 2, 3, 200))  # averaging spreads with the root of the steps
    for _ in range(2):
        normals, area = _triangle_normals(v, triangles)
        for _ in range(steps):
            a, b = normals[left], normals[right]
            weight = np.exp(-((a - b) ** 2).sum(1, keepdims=True) / (2 * tilt ** 2))
            normals = (normals * area + _sum_by(left, weight * area[right] * b, len(triangles))
                       + _sum_by(right, weight * area[left] * a, len(triangles)))
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        for _ in range(15):
            center = v[triangles].mean(1)
            v = v + _sum_by(corners, np.concatenate([
                normals * ((center - v[corner]) * normals).sum(1, keepdims=True) for corner in triangles.T]), len(v)) / uses
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v.astype(np.float64)), o3d.utility.Vector3iVector(triangles))
    m.compute_vertex_normals()
    return v, np.asarray(m.vertex_normals, np.float32)


def simplify(vertices, triangles):
    """Halve the number of triangles, mostly in flat areas. Returns (vertices, triangles, vertex normals)."""
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices.astype(np.float64)),
                                  o3d.utility.Vector3iVector(triangles))
    # Not the faster version in o3d.t: it leaves edges with more than two triangles
    m = m.simplify_quadric_decimation((len(triangles) + 1) // 2)
    m.compute_vertex_normals()
    return (np.asarray(m.vertices, np.float32), np.asarray(m.triangles, np.int32),
            np.asarray(m.vertex_normals, np.float32))


def save_cloud(path, points, normals):
    if str(path).lower().endswith(".xyz"):  # Open3D garbles non-ASCII paths for this format
        np.savetxt(path, np.hstack((points, normals)), fmt="%.4f")
        return
    if not o3d.io.write_point_cloud(str(path), _cloud(points, normals)):
        raise OSError(f"Could not write {path}")


def save_mesh(path, vertices, triangles):
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices.astype(np.float64)),
                                  o3d.utility.Vector3iVector(triangles))
    m.compute_vertex_normals()  # STL needs normals
    if not o3d.io.write_triangle_mesh(str(path), m):
        raise OSError(f"Could not write {path}")


def export(path, temp, save, *arrays):
    """save(path, *arrays), but an existing file stays intact until the new one is complete."""
    temp.mkdir()  # a folder, as obj files come with an mtl file and refer to it by name
    save(temp / path.name, *arrays)
    for file in temp.iterdir():
        file.replace(path.with_name(file.name))
    temp.rmdir()


def load_checkpoint(path, mesh):
    """Read a ply file of `save_cloud` or `save_mesh` as (points, normals, triangles or None)."""
    if mesh:
        m = o3d.io.read_triangle_mesh(str(path))
        m.compute_vertex_normals()
        result = (np.asarray(m.vertices, np.float32), np.asarray(m.vertex_normals, np.float32),
                  np.asarray(m.triangles, np.int32))
    else:
        result = *_arrays(o3d.io.read_point_cloud(str(path))), None
    if not len(result[0]) or len(result[0]) != len(result[1]):  # Open3D only prints a warning
        raise OSError(f"Could not read {path}")
    return result


def copy_scan(source, target):
    """Copy a scan folder to the new folder `target`."""
    if target.exists():
        raise FileExistsError(f"{target} already exists")
    if target.resolve().is_relative_to(source.resolve()):  # the copy would contain itself, without end
        raise OSError(f"The project folder is inside the scan {source}")
    # Only a complete copy gets the final name.
    partial = target.with_name(f"{target.name}.part")
    shutil.rmtree(partial, ignore_errors=True)
    try:
        shutil.copytree(source, partial)
        partial.rename(target)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise


def delete_scans(paths):
    """Delete scan folders, and the folders of their groups if nothing else is in them."""
    for path in paths:
        partial = path.with_name(f"{path.name}.part")
        shutil.rmtree(partial, ignore_errors=True)
        path.rename(partial)  # on Windows, this fails before anything is lost if another program uses a file
        shutil.rmtree(partial)
        with suppress(OSError):  # not empty
            path.parent.rmdir()
