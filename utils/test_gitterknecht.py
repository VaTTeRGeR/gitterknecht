"""Run from the project folder: python -m unittest utils.test_gitterknecht"""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cbor2
import numpy as np

from gitterknecht import estimate, process, project, usb

DEVICE_DIR = "/storage/00000000-0000-0000-0000-000000000000/TX3App/projectgroup/Group_1/Project_2"


def write_project(folder, rng):
    """A made-up scan of a 20 mm sphere: two frames, the second one with a turned scanner."""
    frame = folder / "frame0"
    frame.mkdir(parents=True)
    (folder / "scan.proj").write_text("<scanResolutionValue>0.5</scanResolutionValue>")
    counts, clouds, poses = [], [], []
    for angle in (0, 2):
        r = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        t = r @ [0, 0, -100.0]
        world = rng.normal(size=(9000, 3))
        world *= 20 / np.linalg.norm(world, axis=1, keepdims=True)
        world = world[world[:, 2] < 0]  # the side the scanner sees
        clouds.append((world - t) @ r)
        counts.append([len(world) - 10, 10])
        poses.append(np.r_[r.T.ravel(), t])  # stored column by column
    points = np.concatenate(clouds).astype("<f4")
    weights = np.ones(len(points), "u1")
    points[-5:], weights[-5:] = 999, 0  # deleted points
    points.tofile(frame / "FrameCloud_0.dat")
    weights.tofile(frame / "WeightFile_0.dat")
    np.array(poses, "<f8").tofile(frame / "RtFile_0.dat")
    np.array([[2, *c] for c in counts], "<i4").tofile(frame / "LaserInfo.dat")
    write_markers(frame / "marker.bin", [-1, 65536, 0])


def write_markers(path, flags=None):
    """Three markers at z = -20, facing down, the first one 3 mm wide. With flags as newer files have them."""
    n = 3
    fields = [np.array([[x, 0, -20] for x in (0, 5, 10)], "<f8"), np.tile(np.array([0, 0, -1], "<f8"), (n, 1)),
              np.array([3, 6, 12], "<f8")]
    more = [3 * [-1]] if flags is None else [[0, 1, 2], flags, 3 * [9], 3 * [-1]]
    fields += [np.array(x, "<i4") for x in more]
    path.write_bytes(struct.pack("<I", n) + b"".join(x.tobytes() for x in fields))


def make_window(test):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from gitterknecht import app

    test.qt = app.QApplication.instance() or app.QApplication([])
    if not hasattr(test, "last"):  # never touch the user's own file
        tmp = tempfile.TemporaryDirectory()
        test.addCleanup(tmp.cleanup)
        test.last = Path(tmp.name, "last.ini")
        patcher = mock.patch.object(app, "LAST_PROJECTS", test.last)
        patcher.start()
        test.addCleanup(patcher.stop)
    window = app.MainWindow()

    def close():
        window.clean, window.busy = window.layers, False  # do not ask about unsaved changes or running work
        window.close()

    test.addCleanup(close)
    return window


def show_cloud(window):
    """Without a visible cloud, most tools are locked."""
    from gitterknecht import app
    points = np.float32([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    window.change([app.Layer("a", points, points, 0.1, app.COLORS[0])])


def run_here(window):
    """Work without the worker process, so that results are there at once."""
    def run(text, done, function, *args, partial=()):
        window.partial = partial
        try:
            result, error = function(*args), None
        except Exception as e:
            result, error = None, e
        window._finish(done, result, error)

    window.run = run


class ProjectTest(unittest.TestCase):
    def test_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp, "Group_1", "Project_1")
            write_project(folder, np.random.default_rng(0))
            self.assertEqual(project.find_projects(tmp), [folder])
            points, normals = process.load(folder, project.resolution(folder))
            self.assertGreater(len(points), 3000)
            np.testing.assert_allclose(np.linalg.norm(points, axis=1), 20, atol=0.1)
            # normals point outwards, to the scanner
            self.assertGreater(np.median((points * normals).sum(1)), 19)

            np.array([2, 5], "<i4").tofile(folder / "frame0" / "LaserInfo.dat")
            with self.assertRaises(ValueError):
                project.load_raw(folder, 0.5)

    @mock.patch.object(project, "FRAMES_PER_FILE", 1)
    def test_trim(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp, "Project_1")
            write_project(folder, np.random.default_rng(0))
            frame = folder / "frame0"
            n = project.points_per_frame(frame / "LaserInfo.dat")[0]
            weights = np.fromfile(frame / "WeightFile_0.dat", "u1")
            weights[:n:3] = 0
            weights.tofile(frame / "WeightFile_0.dat")
            for name, dtype, split in (("FrameCloud", "<f4", 3 * n), ("WeightFile", "u1", n), ("RtFile", "<f8", 12)):
                a = np.fromfile(frame / f"{name}_0.dat", dtype)
                a[:split].tofile(frame / f"{name}_0.dat")
                a[split:].tofile(frame / f"{name}_1.dat")
            before = project.load_raw(folder, 0.5)
            project.trim(folder)
            for a, b in zip(project.load_raw(folder, 0.5), before):
                np.testing.assert_array_equal(a, b)
            kept = np.count_nonzero(weights)
            self.assertEqual(sum(p.stat().st_size for p in frame.glob("FrameCloud_*")), 12 * kept)
            self.assertEqual(estimate.sample(folder, 10**6).total, kept)

            (frame / "WeightFile_0.dat").write_bytes(bytes(np.count_nonzero(weights[:n])))  # nothing left in a file
            project.trim(folder)
            self.assertEqual((frame / "FrameCloud_0.dat").stat().st_size, 0)
            self.assertEqual(len(estimate.sample(folder, 10**6).points), np.count_nonzero(weights[n:]))
            self.assertGreater(len(project.load_raw(folder, 0.5)[0]), 1000)

            (frame / "WeightFile_1.dat").write_bytes(b"1")
            with self.assertRaises(ValueError):
                project.trim(folder)
            for p in frame.glob("FrameCloud_*"):  # like a white-light scan
                p.unlink()
            project.trim(folder)
            self.assertEqual((frame / "WeightFile_1.dat").read_bytes(), b"1")

    def test_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(project.read_markers(tmp).shape, (0, 7))
            file = Path(tmp, "frame0", "marker.bin")
            file.parent.mkdir()
            write_markers(file)
            expected = [[0, 0, -20, 0, 0, -1, 3], [5, 0, -20, 0, 0, -1, 6], [10, 0, -20, 0, 0, -1, 12]]
            np.testing.assert_array_equal(project.read_markers(tmp), expected)
            write_markers(file, [-1, 65536, 0])  # the second one was rejected
            np.testing.assert_array_equal(project.read_markers(tmp), expected[::2])
            file.write_bytes(bytes(4))
            self.assertEqual(project.read_markers(tmp).shape, (0, 7))
            for damaged in b"", b"\1\0\0\0":
                file.write_bytes(damaged)
                with self.assertRaises(ValueError):
                    project.read_markers(tmp)

    def test_invalid_points(self):
        """One NaN must not affect the other points."""
        with tempfile.TemporaryDirectory() as tmp:
            write_project(Path(tmp), np.random.default_rng(0))
            file = Path(tmp, "frame0", "FrameCloud_0.dat")
            points = np.fromfile(file, "<f4")
            before = len(project.load_raw(tmp, 0.5)[0])
            points[[0, 30]] = np.nan, np.inf
            points.tofile(file)
            after = project.load_raw(tmp, 0.5)[0]
            self.assertTrue(np.isfinite(after).all())
            self.assertAlmostEqual(len(after), before, delta=2)
            self.assertTrue(np.isfinite(estimate.sample(tmp, 10**6).points).all())

            a = np.ones((2, 3, 3), "<f4")
            a[0, 1, 2] = np.nan
            Path(tmp, "c").write_bytes(struct.pack("<II", 3, 0) + a.tobytes())
            points, normals = project.read_vendor_cloud(Path(tmp, "c"))
            np.testing.assert_array_equal(points, np.ones((2, 3)))
            self.assertEqual(len(normals), 2)

    def test_incomplete_copies_are_not_listed(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in "Project_1", "Project_2.part", "Project_3.1234abcd.part":
                Path(tmp, "Group_1", name).mkdir(parents=True)
                Path(tmp, "Group_1", name, "scan.proj").touch()
            self.assertEqual(project.find_projects(tmp), [Path(tmp, "Group_1", "Project_1")])

    def test_vendor_cloud_with_color(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = np.arange(18, dtype="<f4").reshape(3, 2, 3)
            Path(tmp, "c").write_bytes(struct.pack("<II", 2, 1) + a.tobytes())
            points, normals = project.read_vendor_cloud(Path(tmp, "c"))
            np.testing.assert_array_equal(points, a[0])
            np.testing.assert_array_equal(normals, a[1])


    def test_cloud_without_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "frame0").mkdir()
            Path(tmp, "frame0", "cloud.bin").write_bytes(struct.pack("<II", 0, 0))
            with self.assertRaisesRegex(ValueError, "no usable points"):
                process.load(tmp, 0.5)


class EstimateTest(unittest.TestCase):
    def test_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp, "Project_1")
            write_project(folder, np.random.default_rng(0))
            full = estimate.sample(folder, 10**6)
            self.assertEqual((full.every, len(full.points)), (1, full.total - 5))  # 5 points are deleted
            part = estimate.sample(folder, 1500)
            self.assertGreater(part.every, 4)
            for voxel in (0.5, 1, 2):
                n = len(project.load_raw(folder, voxel)[0])
                self.assertEqual(estimate._sizes(full, voxel)[0], n)
                self.assertAlmostEqual(estimate._sizes(part, voxel)[0] / n, 1, delta=0.3)

            seconds, peak, kept = estimate.total_cost([full, full], 0.5)
            self.assertEqual(len(seconds), 2)
            self.assertEqual(kept, 2 * estimate.load_cost(full, 0.5)[2])

            (folder / "frame0" / "FrameCloud_0.dat").unlink()  # like a white-light scan
            np.array([7, 0], "<u4").tofile(folder / "frame0" / "cloud.bin")
            self.assertEqual(estimate._sizes(estimate.sample(folder, 1500), 0.5), (7, 0, 0))

    def test_time_left(self):
        window = make_window(self)
        from gitterknecht import app

        self.assertIsNone(app.sample_scans([Path("missing")]))
        window.loading = "Loading…", app.time.monotonic() + 30.2, 200
        window._show_time_left()
        self.assertEqual(window.dialog.label.text(), "Loading… about 4 min left")
        window.loading = "Loading…", app.time.monotonic() - 5, 0
        window._show_time_left()
        self.assertEqual(window.dialog.label.text(), "Loading… about 1 s left, slower than expected")


    @unittest.skipUnless(sys.platform == "win32", "only measured on Windows")
    def test_used_ram(self):
        before = estimate.used_ram()
        self.assertGreater(before, 20e6)
        data = np.ones(25_000_000)
        self.assertAlmostEqual(estimate.used_ram() - before, data.nbytes, delta=20e6)
        with ProcessPoolExecutor(1) as pool:
            before = estimate.used_ram()
            pool.submit(int).result()
            self.assertGreater(estimate.used_ram() - before, 3e6)  # the worker


class ProcessTest(unittest.TestCase):
    def test_warning_without_console(self):
        code = ("import sys; sys.stdout = None\n"  # like pythonw
                "from gitterknecht import process\n"
                "process.load_checkpoint('missing.ply', False)")
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
        self.assertIn("OSError: Could not read missing.ply", result.stderr)

    def test_align_and_mesh(self):
        # an ellipsoid with a bump, so that there is one right answer
        rng = np.random.default_rng(1)
        d = rng.normal(size=(40000, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        points = d * [30, 20, 12] * (1 + 0.5 * np.exp(-8 * ((d - [0.6, 0.64, 0.48]) ** 2).sum(1)))[:, None]
        pc = process._cloud(points, d)
        pc.estimate_normals()
        points, normals = process._arrays(pc)
        r = process.o3d.geometry.get_rotation_matrix_from_xyz((2, 0.7, -1))
        moved = points @ r.T + [100, -50, 10], normals @ r.T
        t, overlap = process.align(moved, (points, normals), 0.5)
        self.assertGreater(overlap, 0.95)
        np.testing.assert_allclose(moved[0] @ t[:3, :3].T + t[:3, 3], points, atol=0.2)

        self.assertEqual(process.align(moved, (points, normals), 0.5, search=False)[1], 0)  # too far apart

        vertices, triangles, _ = process.mesh(points, normals, 0.5)
        self.assertGreater(len(triangles), 5000)
        with tempfile.TemporaryDirectory() as tmp:
            for ext in process.MESH_FORMATS:
                process.save_mesh(Path(tmp, f"ä.{ext}"), vertices, triangles)
                self.assertGreater(Path(tmp, f"ä.{ext}").stat().st_size, 1000)
            for ext in process.CLOUD_FORMATS:
                process.save_cloud(Path(tmp, f"ä.{ext}"), points, normals)
                self.assertGreater(Path(tmp, f"ä.{ext}").stat().st_size, 1000)


    def test_mesh_holes(self):
        rng = np.random.default_rng(1)
        d = rng.normal(size=(20000, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        d = d[(d[:, 2] > -0.6) & (d[:, 0] < 0.95)].astype("f4")  # a ball of 60 mm with an open bottom and a 19 mm hole
        d = d[np.unique(project.voxel_keys(30 * d, 1.5), return_index=True)[1]]

        def mesh(holes):
            vertices, triangles, _ = process.mesh(30 * d, d, 0.2, holes)  # voxel size far too small, as with white light
            return vertices, triangles, vertices[process._border(triangles)[:, 0]]

        # Only the two real holes are open, there are none between the points
        border = mesh(0)[2]
        side = border[:, 0] > 20
        self.assertTrue(side.any() and (~side).any())
        self.assertLess(border[~side, 2].max(), -10)
        border = mesh(30)[2]
        self.assertGreater(len(border), 0)
        self.assertLess(border[:, 2].max(), -10)  # the bottom is wider
        vertices, triangles, border = mesh(1000)
        self.assertEqual(len(border), 0)
        self.assertLess(np.abs(vertices).max(), 40)  # nothing flares out
        m = process.o3d.geometry.TriangleMesh(process.o3d.utility.Vector3dVector(vertices.astype("f8")),
                                              process.o3d.utility.Vector3iVector(triangles))
        self.assertTrue(m.is_edge_manifold(False) and m.is_vertex_manifold() and m.is_orientable())

    def test_mesh_loose_pieces(self):
        rng = np.random.default_rng(1)
        d = rng.normal(size=(30000, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        x = np.arange(-1.5, 1.6, 0.5)
        sheet = np.stack(np.meshgrid(x, x, [0]), -1).reshape(-1, 3)
        up = np.tile([0, 0, 1], (len(sheet), 1))
        hole = d[:, 2] > -0.95  # 12 mm wide
        points = np.concatenate((20 * d[hole], sheet + [0, 0, 25], 6 * d[:3000] + [40, 0, 0]))  # part, floater, small part
        normals = np.concatenate((d[hole], up, d[:3000]))

        def mesh(holes, pieces):
            """Whether there is something at the floater, at the small part and in the hole."""
            vertices, triangles, _ = process.mesh(points, normals, 0.5, holes, pieces)
            self.assertLess(np.abs(np.linalg.norm(vertices, axis=1)[vertices[:, 2] < -15] - 20).max(), 2)
            return ((vertices[:, 2] > 22).any(), (vertices[:, 0] > 30).any(),
                    len(process._border(triangles)) == 0)

        self.assertEqual(mesh(0, 0), (True, True, False))
        self.assertEqual(mesh(0, 1), (False, True, False))
        self.assertEqual(mesh(0, 20), (False, False, False))
        self.assertEqual(mesh(15, 1), (False, True, True))  # closes the hole, but not the surface around the floater
        self.assertEqual(mesh(1000, 1), (False, True, True))
        points[hole.sum():][:len(sheet), 2] = -23  # in front of the hole; the lid must not bulge out to it
        self.assertEqual(mesh(15, 1), (False, True, True))

    def test_align_markers(self):
        rng = np.random.default_rng(1)

        def markers(n):
            normals = rng.normal(size=(n, 3))
            return np.column_stack((rng.uniform(-100, 100, (n, 3)), normals / np.linalg.norm(normals, axis=1)[:, None],
                                    np.full(n, 6)))

        part, r = markers(5), process.o3d.geometry.get_rotation_matrix_from_xyz((2, 0.7, -1))
        moved = np.vstack((markers(10), part))
        moved = np.hstack((moved[:, :3] @ r.T + [500, -50, 10], moved[:, 3:6] @ r.T, moved[:, 6:]))

        def align(there):
            listed_twice = there + [0.3, 0, 0, 0, 0, 0, 0]
            return process.align_markers(moved, np.vstack((there, listed_twice, markers(10))))

        t, count = align(part)
        self.assertEqual(count, 5)  # not the ones listed twice
        np.testing.assert_allclose(moved[-5:, :3] @ t[:3, :3].T + t[:3, 3], part[:, :3], atol=0.4)
        self.assertLess(align(part + [0, 0, 0, 0, 0, 0, 6])[1], 4)  # other size
        self.assertLess(align(part * [1, 1, 1, -1, -1, -1, 1])[1], 4)  # facing the other way
        none = np.empty((0, 10))
        for a, b in (none, part), (part, none), (part[:1], part):
            self.assertEqual(process.align_markers(a, b)[1], 0)

    def test_cut_markers(self):
        x = np.arange(-15, 15.1, 0.5)
        plate = np.stack(np.meshgrid(x, x, [0]), -1).reshape(-1, 3).astype("f4")
        aside = np.linalg.norm(plate[:, :2], axis=1)
        plate[aside < 5, 2] = 0.5  # the sticker of a marker with a 6 mm dot
        up = np.tile(np.float32([0, 0, 1]), (len(plate), 1))
        marker = np.array([[0, 0, 0.5, 0, 0, 1, 6]])

        def check(points, expected, *distances):
            kept = process.cut_markers([(points, up[:len(points)])], 0.5, marker, *distances)[0]
            self.assertEqual(sorted(kept.tolist()), sorted(expected.tolist()))

        def split(cloud, markers, expand):
            """The points and normals of the filled surface, after checking that the others are unchanged."""
            points, normals = process.cut_markers([cloud], 0.5, markers, 1, 2, expand)
            outside = cloud[0][np.linalg.norm(cloud[0][:, :2], axis=1) > 5 + expand]
            filled = np.linalg.norm(points[:, :2], axis=1) <= 5 + expand
            self.assertEqual(sorted(points[~filled].tolist()), sorted(outside.tolist()))
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5)
            return points[filled], normals[filled]

        for expand in 0, 0.75:
            for markers in marker, np.repeat(marker, 2, 0):  # often listed twice
                points, normals = split((plate, up), markers, expand)
                np.testing.assert_allclose(points[:, 2], 0, atol=1e-5)
                np.testing.assert_allclose(normals[:, 2], 1, atol=1e-5)
                self.assertGreater(len(points), 0.8 * np.pi * (5 + expand) ** 2 / 0.5 ** 2)
        half = plate[:, 0] < 2  # nothing beyond the edge of the part
        self.assertLess(split((plate[half], up[half]), marker, 0.75)[0][:, 0].max(), 2)

        axis = np.float32([0, 0, -20])  # of a pipe along y
        round_up = plate * [1, 1, 0] - axis * [0, 0, 1]
        round_up[:, 2] = np.sqrt(20 ** 2 - plate[:, 0] ** 2)
        n = (round_up * [1, 0, 1] / 20).astype("f4")
        pipe = (round_up + axis + n * plate[:, 2:]).astype("f4")
        points, normals = split((pipe, n), marker, 0.75)
        out = (points - axis) * [1, 0, 1]
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), 20, atol=0.1)
        self.assertGreater((out / 20 * normals).sum(1).min(), 0.99)

        back = plate * np.float32([1, 1, 0]) - np.float32([0, 0, 1])  # the other side of a thin part stays
        both = process.cut_markers([(plate, up), (back, -up)], 0.5, marker, 1, 2, 0.75)[0]
        self.assertEqual((both[:, 2] == -1).sum(), len(back))
        deep = marker + [0, 0, 1.5, 0, 0, 0, 0]  # does not fit the surface, so nothing is filled
        self.assertEqual(len(split((plate, up), deep, 0.75)[0]), 0)
        line = np.float32([[0, 0, z] for z in (-1.6, -1.4, 1.4, 1.6)])  # 2 mm behind to 1 mm in front
        check(line, line[[0, 3]], 1, 2, 0)
        check(line, line[:2], 5, 0, 0)
        with self.assertRaises(ValueError):
            check(line, line[:0], 5, 5, 0)

        def height(holes, cloud):
            """Highest point of the mesh at the marker, None if there is a hole."""
            vertices = process.mesh_clouds([cloud], 0.5, holes)[0]
            return vertices[np.linalg.norm(vertices[:, :2], axis=1) < 2, 2].max(initial=-np.inf)

        cut = process.cut_markers([(plate, up)], 0.5, marker, 1, 2, 0.75)
        self.assertGreater(height(12, (plate, up)), 0.4)
        for holes in 0, 12:
            self.assertLess(abs(height(holes, cut)), 0.02)

    def test_cut_markers_on_bends(self):
        x = np.arange(-15, 15.1, 0.5)
        flat = np.stack(np.meshgrid(x, x), -1).reshape(-1, 2)
        turn = np.array([[0.8, 0.6], [-0.6, 0.8]])  # the bend is not along an axis
        aside = np.linalg.norm(flat, axis=1)

        def edge(u):  # two flat surfaces, meeting below the sticker
            return -np.maximum(u - 3, 0), -1.0 * (u > 3)

        def hollow(u):  # a flat surface that runs into a concave cylinder
            part = np.clip(u, 0, 9)
            return 12 - np.sqrt(12 ** 2 - part ** 2), part / np.sqrt(12 ** 2 - part ** 2)

        def cylinder(u):
            part = np.clip(u, -10, 10)
            return 15 - np.sqrt(15 ** 2 - part ** 2), part / np.sqrt(15 ** 2 - part ** 2)

        # A perfectly sharp edge gets rounded within 1.5 mm, the others must fit closely.
        for shape, limit in (edge, 0.45), (hollow, 0.1), (cylinder, 0.1):
            with self.subTest(shape.__name__):
                def at(xy):
                    height, slope = shape(xy @ turn[0])
                    n = np.column_stack((-slope[:, None] * turn[0], np.ones(len(xy))))
                    return height, n / np.linalg.norm(n, axis=1, keepdims=True)

                height, n = at(flat)
                part = np.column_stack((flat, height))
                points = (part + 0.2 * n * (aside < 5)[:, None]).astype("f4")
                marker = np.array([[0, 0, 0.2, 0, 0, 1, 6], [0.4, 0, 0.2, 0, 0, 1, 6]])  # listed twice
                points, normals = process.cut_markers([(points, n.astype("f4"))], 0.5, marker, 1, 2, 0.75)
                inside = np.linalg.norm(points[:, :2], axis=1) < 4.5
                height, n = at(points[inside, :2].astype("f8"))
                self.assertGreater(inside.sum(), 0.8 * np.pi * 4.5 ** 2 / 0.5 ** 2)
                error = np.abs(points[inside, 2] - height)
                self.assertLess(error.max(), limit)
                self.assertLess(error.mean(), 0.06)
                self.assertGreater(np.median((normals[inside] * n).sum(1)), 0.99)

    def test_resample_ignores_noise(self):
        rng = np.random.default_rng(0)
        d = rng.normal(size=(40000, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        height = rng.normal(scale=0.02, size=len(d))
        height[:2000] += 0.3  # all on one side
        cloud = (d * (5 + height)[:, None]).astype("f4"), d.astype("f4")
        far = np.float32([[20, 0, 0]]), np.float32([[1, 0, 0]])
        before = cloud[0].copy()

        def error(points):
            return np.linalg.norm(points, axis=1) - 5

        points, normals = process.resample([cloud, far], 0.4)
        np.testing.assert_array_equal(cloud[0], before)  # undo shares the arrays
        self.assertLess(len(points), len(d) / 5)
        self.assertLess(np.abs(error(points)).max(), 0.1)  # also without the point far away
        self.assertLess(abs(error(points).mean()), 0.005)  # neither pulled outwards nor shrunk
        self.assertGreater(error(process.merge([cloud], 0.4)[0]).mean(), 0.01)  # unlike an average
        self.assertGreater((points * normals).sum(1).min(), 0)
        # every part of the ball is still covered
        gaps = process._cloud(5 * d).compute_point_cloud_distance(process._cloud(points))
        self.assertLess(np.max(gaps), 0.8)

        sparse = process.resample([(cloud[0][2000:4000], cloud[1][2000:4000])], 0.05)[0]  # as with white light
        self.assertGreater(len(sparse), 1800)
        with self.assertRaises(ValueError):
            process.resample([(cloud[0][:3], cloud[1][:3])], 0.4)

    def test_smooth_keeps_edges(self):
        box = process.o3d.geometry.TriangleMesh.create_box(10, 10, 1).subdivide_midpoint(6)
        exact, triangles = np.asarray(box.vertices), np.asarray(box.triangles, np.int32)
        noisy = (exact + np.random.default_rng(0).normal(scale=0.01, size=exact.shape)).astype("f4")
        before = noisy.copy()
        smoothed, normals = process.smooth(noisy, triangles)
        np.testing.assert_array_equal(noisy, before)  # undo shares the arrays
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-3)

        inner = ((exact[:, :2] > 1) & (exact[:, :2] < 9)).all(1)  # top and bottom, 1 mm apart
        height = (smoothed - exact)[inner, 2]
        self.assertLess(height.std(), 0.005)
        self.assertLess(abs(height[exact[inner, 2] > 0.5].mean()), 0.002)  # does not get thinner
        edge = ((exact == 0) | (exact == [10, 10, 1])).sum(1) > 1
        self.assertLess(np.linalg.norm(smoothed - exact, axis=1)[edge].mean(), 0.03)

    def test_simplify_keeps_shape(self):
        box = process.o3d.geometry.TriangleMesh.create_box(10, 10, 1).subdivide_midpoint(5)
        points, triangles = np.asarray(box.vertices, "f4"), np.asarray(box.triangles, np.int32)
        before = points.copy()
        vertices, fewer, normals = process.simplify(points, triangles)
        np.testing.assert_array_equal(points, before)  # undo shares the arrays
        self.assertAlmostEqual(len(fewer), len(triangles) / 2, delta=10)
        self.assertEqual(len(vertices), len(normals))
        a, b, c = (vertices[corner] for corner in fewer.T)
        self.assertAlmostEqual((a * np.cross(b, c)).sum() / 6, 100, delta=0.1)  # volume; also closed, not inside out

    def test_refine_thin_part(self):
        """Inside and outside of a 1 mm thick box, scanned separately: only the rim is in both."""
        def grid(x, y, z, normal):
            p = np.stack(np.meshgrid(x, y, z), -1).reshape(-1, 3)
            return p, np.tile(np.float64(normal), (len(p), 1))

        def box(x, y, bottom, side):  # side 1: outside, -1: inside
            u, v, w = np.arange(-x, x, 0.4), np.arange(-y, y, 0.4), np.arange(bottom, 20, 0.4)
            return [grid(u, v, [bottom], (0, 0, -side)), grid([x], v, w, (side, 0, 0)), grid([-x], v, w, (-side, 0, 0)),
                    grid(u, [y], w, (0, side, 0)), grid(u, [-y], w, (0, -side, 0))]

        u, v = np.arange(-30, 30, 0.4), np.arange(-20, 20, 0.4)
        rim, up = grid(u, v, [20], (0, 0, 1))
        edge = (abs(rim[:, 0]) > 29) | (abs(rim[:, 1]) > 19)
        lip = [(rim[edge], up[edge]), *(grid(x, y, np.arange(17, 20, 0.4), n) for x, y, n in (
            ([30], v, (1, 0, 0)), ([-30], v, (-1, 0, 0)), (u, [20], (0, 1, 0)), (u, [-20], (0, -1, 0))))]
        inside, outside = ([np.concatenate(a) for a in zip(*parts)]
                           for parts in (box(29, 19, 1, -1) + lip, box(30, 20, 0, 1) + lip[:1]))
        r = process.o3d.geometry.get_rotation_matrix_from_xyz((0.05, -0.04, 0.06))
        moved = outside[0] @ r.T + [2, -1.5, 2], outside[1] @ r.T
        t, overlap = process.align(moved, inside, 0.4, search=False)
        self.assertGreater(overlap, 0.05)
        np.testing.assert_allclose(moved[0] @ t[:3, :3].T + t[:3, 3], outside[0], atol=0.2)


class MoveTest(unittest.TestCase):
    def test_drag_and_undo(self):
        window = make_window(self)
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent
        from gitterknecht import app

        view = window.view
        view.resize(801, 601)
        points = np.random.default_rng(0).uniform(-5, 5, (500, 3)).astype("f4")
        normals = np.tile(np.float32([0, 0, 1]), (500, 1))
        window.change([app.Layer(n, points, normals, 0.1, app.COLORS[0], source=Path(n)) for n in "ab"])
        window.list.setCurrentRow(1)
        view.setCameraPosition(distance=30, elevation=90, azimuth=-90)  # looks down: x is right, y is up
        pixel = 2 * 30 * np.tan(np.radians(view.opts["fov"] / 2)) / view.width()

        def drag(dx, dy, modifiers=Qt.KeyboardModifier.NoModifier, x0=400, y0=300):
            right, none = Qt.MouseButton.RightButton, Qt.MouseButton.NoButton
            for kind, handler, x, y, button in (
                    (QEvent.Type.MouseButtonPress, view.mousePressEvent, x0, y0, right),
                    (QEvent.Type.MouseMove, view.mouseMoveEvent, x0 + dx / 2, y0 + dy / 2, none),
                    (QEvent.Type.MouseMove, view.mouseMoveEvent, x0 + dx, y0 + dy, none),
                    (QEvent.Type.MouseButtonRelease, view.mouseReleaseEvent, x0 + dx, y0 + dy, right)):
                handler(QMouseEvent(kind, QPointF(x, y), QPointF(x, y), button, right, modifiers))

        for tool in window.tools.actions():  # with these it turns the view
            tool.setChecked(True)
            drag(50, 20)
            self.assertIs(window.layers[1].points, points)
            tool.setChecked(False)
        view.setCameraPosition(distance=30, elevation=90, azimuth=-90)

        drag(50, 20)
        shift = np.array([50, -20, 0]) * pixel
        a, b = window.layers  # moving loses nothing, so it needs no checkpoint, even for a raw scan
        np.testing.assert_allclose(b.points, points + shift, atol=0.05)
        self.assertEqual((b.name, b.source, b.visible), ("b", Path("b"), True))
        self.assertIs(a.points, points)

        middle = (points.min(0) + points.max(0)) / 2
        x, y = 400.5 + 50 + middle[0] / pixel, 300.5 + 20 - middle[1] / pixel  # the layer's center on the screen
        # from its right to above it: 90 degrees counterclockwise around the axis into the screen
        drag(-200, -200, Qt.KeyboardModifier.ShiftModifier, x + 200, y)
        np.testing.assert_allclose(window.layers[1].normals, normals, atol=1e-3)
        turned = (points - middle)[:, [1, 0, 2]] * [-1, 1, 1] + middle + shift
        np.testing.assert_allclose(window.layers[1].points, turned, atol=0.05)

        window.undo()  # both drags at once
        self.assertIs(window.layers[1].points, points)

        window.move_actions[1].trigger()
        far = points + np.float32([100, 0, 0])
        mesh = app.Layer("mesh", far, normals, 0.1, app.COLORS[0], np.int32([[0, 1, 2]]), visible=False)
        window.change([*window.layers, mesh])
        before = window.layers
        drag(50, 20)
        for old, new in zip(before, window.layers, strict=True):
            np.testing.assert_allclose(new.points, old.points + shift, atol=0.05)
            self.assertEqual((new.id, new.visible), (old.id, old.visible))
        self.assertIs(window.layers[2].triangles, mesh.triangles)

        # around the center of the visible layers, so the hidden one goes from their right to above them
        drag(-200, -200, Qt.KeyboardModifier.ShiftModifier, x + 200, y)
        for old, new in zip(before, window.layers, strict=True):
            turned = (old.points - middle)[:, [1, 0, 2]] * [-1, 1, 1] + middle + shift
            np.testing.assert_allclose(new.points, turned, atol=0.1)

        window.undo()  # both drags at once
        self.assertEqual(window.layers, before)

        window.view.dragged.emit(QPointF(400, 300), QPointF(450, 320), False)
        window.undo()  # while dragging
        layers = window.layers
        window.view.dropped.emit()
        self.assertIs(window.layers, layers)

    def test_pan(self):
        window = make_window(self)
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent, QVector3D

        view = window.view
        view.resize(801, 601)
        middle, none = Qt.MouseButton.MiddleButton, Qt.KeyboardModifier.NoModifier
        viewport = (0, 0, view.width(), view.height())
        for orthographic in (False, True):
            view.set_orthographic(orthographic)
            for elevation, azimuth in ((90, -90), (0, 0), (5, 45), (-60, 200)):
                with self.subTest(orthographic=orthographic, elevation=elevation, azimuth=azimuth):
                    view.setCameraPosition(pos=QVector3D(1, 2, 3), distance=30, elevation=elevation, azimuth=azimuth)
                    for kind, handler, x, y in ((QEvent.Type.MouseButtonPress, view.mousePressEvent, 400, 300),
                                                (QEvent.Type.MouseMove, view.mouseMoveEvent, 420, 310),
                                                (QEvent.Type.MouseMove, view.mouseMoveEvent, 450, 320)):
                        handler(QMouseEvent(kind, QPointF(x, y), QPointF(x, y), middle, middle, none))
                    # what was at the rotation center stays under the mouse
                    p = (view.projectionMatrix(viewport, viewport) * view.viewMatrix()).map(QVector3D(1, 2, 3))
                    self.assertAlmostEqual(p.x() * view.width() / 2, 50, delta=0.01)
                    self.assertAlmostEqual(-p.y() * view.height() / 2, 20, delta=0.01)

    def test_right_button_turns_while_selecting(self):
        window = make_window(self)
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent

        window.show()  # else the rectangle counts as hidden
        view = window.view
        view.resize(801, 601)
        left, right, none = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton, Qt.MouseButton.NoButton
        selected = []
        view.selected.connect(lambda *args: selected.append(args))

        def send(kind, x, button, buttons):
            handler = {QEvent.Type.MouseButtonPress: view.mousePressEvent, QEvent.Type.MouseMove: view.mouseMoveEvent,
                       QEvent.Type.MouseButtonRelease: view.mouseReleaseEvent}[kind]
            handler(QMouseEvent(kind, QPointF(x, 300), QPointF(x, 300), button, buttons, Qt.KeyboardModifier.NoModifier))

        def turned(button):
            """Change of the azimuth by a drag."""
            view.setCameraPosition(distance=30, elevation=30, azimuth=0)
            send(QEvent.Type.MouseButtonPress, 400, button, button)
            send(QEvent.Type.MouseMove, 450, none, button)
            send(QEvent.Type.MouseButtonRelease, 450, button, none)
            return view.opts["azimuth"]

        neutral = turned(left)
        self.assertNotEqual(neutral, 0)
        self.assertEqual(turned(right), 0)
        for tool in window.select_action, window.brush_action, window.sphere_action, window.outline_action:
            with self.subTest(tool.text()):
                tool.setChecked(True)
                self.assertEqual(turned(right), neutral)
                self.assertEqual(selected, [])
        view.outline.stroke = [QPointF(1, 1)]  # its corners belong to the current view
        self.assertEqual(turned(right), 0)

        for tool in window.select_action, window.brush_action:  # both buttons at once
            with self.subTest(tool.text()):
                tool.setChecked(True)
                selected.clear()
                view.setCameraPosition(azimuth=0)
                send(QEvent.Type.MouseButtonPress, 400, left, left)
                send(QEvent.Type.MouseButtonPress, 400, right, left | right)
                send(QEvent.Type.MouseButtonRelease, 400, right, left)
                send(QEvent.Type.MouseMove, 450, none, left)
                self.assertEqual((selected, view.opts["azimuth"]), ([], 0))
                send(QEvent.Type.MouseButtonPress, 450, right, left | right)
                send(QEvent.Type.MouseMove, 500, none, left | right)
                send(QEvent.Type.MouseButtonRelease, 500, left, right)
                self.assertEqual(len(selected), 1)
                send(QEvent.Type.MouseMove, 500, none, right)
                self.assertEqual(view.opts["azimuth"], 0)  # no jump


class MenuTest(unittest.TestCase):
    def test_scanner_status(self):
        window = make_window(self)
        device = window.menuBar().actions()[1].menu()
        checked = []
        window.scanner_checked.connect(checked.append)

        def lines():
            checked.clear()
            device.aboutToShow.emit()
            deadline = time.monotonic() + 5
            while not checked and time.monotonic() < deadline:
                self.qt.processEvents()
                time.sleep(0.01)  # lets the thread run, unlike QSignalSpy.wait
            self.assertEqual(len(checked), 1)
            self.assertFalse(any(a.isEnabled() for a in window.scanner_lines))
            return [a.text() for a in device.actions() if a.isVisible()]

        with mock.patch.object(usb, "Scanner", side_effect=lambda: FakeScanner({})):
            self.assertEqual(lines(), ["Connected", "Battery 91% full", "Storage 2% used", "", "Import…", "",
                                       "Import Geometry only"])
        with mock.patch.object(usb, "Scanner", side_effect=usb.ScannerError):
            self.assertEqual(lines(), ["Disconnected", "", "Import…", "", "Import Geometry only"])

    def test_shortcuts(self):
        window = make_window(self)
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        menus = {m.text().replace("&", ""): [a.text().strip() for a in m.menu().actions()]
                 for m in window.menuBar().actions()}
        self.assertEqual(list(menus), ["File", "Device", "Trimming", "Alignment", "Meshing", "View", "About"])
        self.assertEqual(menus["File"], ["New Project (Ctrl+N)", "Import Project… (Ctrl+I)", "", "Open… (Ctrl+O)",
                                         "Last Projects", "", "Save (Ctrl+S)", "Export… (Ctrl+E)", "",
                                         "Close Project", "Exit"])
        self.assertEqual(menus["Device"], ["Disconnected", "Battery", "Storage", "", "Import…", "", "Import Geometry only"])
        self.assertEqual(menus["Trimming"][:4], ["Rectangle select (S)", "Circle select (C)", "Sphere select (B)",
                                                 "Area select (R)"])
        self.assertEqual(menus["Alignment"], ["Align visible to selected", "Locally Align selected", "Merge visible"])
        self.assertEqual(menus["Meshing"], ["Clean-up Surface under Markers", "Resample visible", "Build Mesh",
                                            "Smooth Mesh", "Simplify Mesh"])
        in_menus = {a for m in window.menuBar().actions() for a in m.menu().actions()}
        self.assertEqual(window.bar.actions()[:2], window.move_actions)
        self.assertLessEqual(set(window.bar.actions()[2:]), in_menus)

        show_cloud(window)
        window.show()
        window.activateWindow()
        self.assertTrue(QTest.qWaitForWindowActive(window))
        QTest.keyClick(window, Qt.Key.Key_C)
        self.assertTrue(window.view.brushing)
        window._start("Working…")
        QTest.keyClick(window, Qt.Key.Key_S)
        window._finish(lambda _: None, None, None)  # before the check, as closing a busy window asks
        self.assertFalse(window.view.selecting)
        QTest.keyClick(window, Qt.Key.Key_S)
        self.assertTrue(window.view.selecting)
        for tool in (window.select_action, window.brush_action, window.sphere_action, window.outline_action):
            tool.setChecked(True)
            QTest.keyClick(window, Qt.Key.Key_Escape)
            self.assertFalse(tool.isChecked())
        view = window.view
        self.assertEqual((view.selecting, view.brushing, view.outlining), (False,) * 3)
        QTest.keyClick(window, Qt.Key.Key_Escape)  # without a tool

        for scene in True, False:
            QTest.keyClick(window, Qt.Key.Key_M)
            self.assertEqual([a.isChecked() for a in window.move_actions], [not scene, scene])
        window._start("Working…")
        QTest.keyClick(window, Qt.Key.Key_M)
        window._finish(lambda _: None, None, None)
        self.assertFalse(window.moves_scene)

    def test_space_toggles_last_tool(self):
        window = make_window(self)
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        from gitterknecht import app

        points = np.float32([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        window.change([app.Layer("a", points, points, 0.1, app.COLORS[0])])
        window.show()
        window.activateWindow()
        self.assertTrue(QTest.qWaitForWindowActive(window))
        window.list.setCurrentRow(0)
        for focus in window.view, window.list:  # in the list, Space would hide the layer
            focus.setFocus()
            self.assertIs(window.focusWidget(), focus)
            window.mode = window.brush_action  # as after the start
            for tool in (window.brush_action, window.select_action, window.sphere_action, window.outline_action):
                if tool is not window.brush_action:
                    tool.setChecked(True)
                    QTest.keyClick(focus, Qt.Key.Key_Space)
                    self.assertIsNone(window.tools.checkedAction())
                QTest.keyClick(focus, Qt.Key.Key_Space)
                self.assertIs(window.tools.checkedAction(), tool)
            QTest.keyClick(focus, Qt.Key.Key_Escape)
            QTest.keyClick(focus, Qt.Key.Key_Space)
            self.assertTrue(window.view.outlining)
            QTest.keyClick(focus, Qt.Key.Key_Space)
            self.assertFalse(window.view.outlining)
        self.assertTrue(window.layers[0].visible)
        window._start("Working…")
        QTest.keyClick(window, Qt.Key.Key_Space)
        window._finish(lambda _: None, None, None)
        self.assertIsNone(window.tools.checkedAction())

    def test_app_icon(self):
        from gitterknecht import app

        make_window(self)
        self.assertEqual({x.width() for x in app.QIcon(str(app.APP_ICON)).availableSizes()}, {16, 20, 24, 32, 40, 48, 64, 128, 256})

    def test_toolbar_buttons(self):
        window = make_window(self)
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest

        window.show()
        window.activateWindow()
        self.assertTrue(QTest.qWaitForWindowActive(window))
        show_cloud(window)
        bar, (selected, scene) = window.bar, window.move_actions
        self.assertEqual(len(bar.buttons), 16)
        for action, button in bar.buttons.items():
            self.assertFalse(button.icon().pixmap(28, 28).toImage().allGray(), action.iconText())  # colored, so it was found
            self.assertIn(f"<b>{action.iconText()}</b>", button.toolTip())

        def check(action):
            """Exactly one button shows what the mouse does."""
            self.assertEqual([a for a, b in bar.buttons.items() if b.isChecked()], [action])

        def click(action):
            QTest.mouseClick(bar.buttons[action], Qt.MouseButton.LeftButton)

        check(selected)
        for tool in window.tools.actions():
            click(tool)
            check(tool)
        self.assertTrue(window.view.outlining)
        click(window.outline_action)  # again: off
        check(selected)
        click(scene)
        check(scene)
        click(scene)
        check(scene)
        self.assertTrue(window.moves_scene)
        QTest.keyClick(window, Qt.Key.Key_S)
        check(window.select_action)
        QTest.keyClick(window, Qt.Key.Key_M)  # changes only what is moved without a selection tool
        check(window.select_action)
        QTest.keyClick(window, Qt.Key.Key_Escape)
        check(selected)
        click(window.brush_action)
        click(scene)
        self.assertFalse(window.view.brushing)
        check(scene)

        click(window.brush_action)
        island = bar.islands[1][0]
        QTest.mousePress(island, Qt.MouseButton.LeftButton, pos=QPoint(1, island.height() // 2))  # next to the buttons
        self.assertEqual(window.view.brush.stroke, [])
        QTest.mouseRelease(island, Qt.MouseButton.LeftButton, pos=QPoint(1, island.height() // 2))
        gap = bar.mapToParent(island.geometry().topLeft() + QPoint(20, -3))
        self.assertIsNone(window.view.childAt(gap))  # the mouse reaches the view between the islands
        window._start("Working…")
        click(scene)
        window._finish(lambda _: None, None, None)
        check(window.brush_action)

    def test_locked_tools(self):
        window = make_window(self)
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        from gitterknecht import app

        window.show()
        window.activateWindow()
        self.assertTrue(QTest.qWaitForWindowActive(window))
        points = np.float32([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        markers = app.with_origin(np.float64([[0, 0, 0, 0, 0, 1, 3]]))

        def layer(name, **values):
            return app.Layer(name, points, points, 0.1, app.COLORS[0], **values)

        def check(*usable):
            for action, button in window.bar.buttons.items():
                self.assertEqual((action.isEnabled(), button.isEnabled()), (action.iconText() in usable,) * 2,
                                 action.iconText())

        move = "Transform selected", "Transform scene"
        select = "Rectangle select", "Circle select", "Sphere select", "Area select"
        one = *move, *select, "Resample visible", "Build Mesh"
        two = *one, "Align visible to selected", "Merge visible"
        meshes = "Smooth Mesh", "Simplify Mesh"
        check()
        self.assertFalse(window.export_action.isEnabled())
        for key in Qt.Key.Key_C, Qt.Key.Key_Space, Qt.Key.Key_M:
            QTest.keyClick(window.view, key)
        self.assertEqual((window.tools.checkedAction(), window.moves_scene), (None, False))

        a, b = layer("a"), layer("b", markers=markers)
        mesh = layer("mesh", triangles=np.int32([[0, 1, 2]]), markers=markers)
        window.change([a, b, mesh])  # the last one is highlighted
        check(*two, "Clean-up Surface under Markers", *meshes)
        self.assertTrue(window.export_action.isEnabled())
        window.list.setCurrentRow(0)
        check(*two, "Clean-up Surface under Markers", "Locally Align selected")
        window.list.selectAll()
        check(*two, "Clean-up Surface under Markers")
        window.list.clearSelection()
        check(*two, "Clean-up Surface under Markers")
        self.assertFalse(window.export_action.isEnabled())

        window.list.setCurrentRow(0)
        window.list.item(1).setCheckState(Qt.CheckState.Unchecked)  # b
        check(*one)
        window.selection = {window.layers[0]: np.array([True, False, False])}
        window.draw()
        check(*one, "Delete selected", "Keep selected")
        window.selection, window.marker_selection = {}, {window.layers[2]: np.array([True])}
        window.draw()
        check(*one, "Delete selected")
        window.brush_action.setChecked(True)
        window.list.item(0).setCheckState(Qt.CheckState.Unchecked)  # only the mesh is left, its marker stays selected
        check(*move, *select, "Delete selected")
        window.marker_action.setChecked(False)
        check(*move)

        self.assertTrue(window.brush_action.isChecked())  # so it goes on with the next cloud
        window.list.item(0).setCheckState(Qt.CheckState.Checked)
        check(*one)
        window.point_action.setChecked(False)
        check(*move, "Resample visible", "Build Mesh")
        QTest.keyClick(window.view, Qt.Key.Key_Space)  # leaves the locked tool, but does not return to it
        self.assertIsNone(window.tools.checkedAction())
        QTest.keyClick(window.view, Qt.Key.Key_Space)
        self.assertIsNone(window.tools.checkedAction())
        window.point_action.setChecked(True)

        window._start("Working…")
        window.list.setCurrentRow(2)  # the list can be used meanwhile
        self.assertFalse(any(button.isEnabled() for button in window.bar.buttons.values()))
        window._finish(lambda _: None, None, None)
        check(*one, *meshes)
        for row in 0, 2:
            window.list.item(row).setCheckState(Qt.CheckState.Unchecked)
        check()  # the highlighted mesh is hidden
        layers = window.layers
        with mock.patch.object(window, "run") as run:
            window.smooth()
            window.simplify()
        run.assert_not_called()
        self.assertIs(window.layers, layers)
        window.undo()
        check()

    def test_toolbar_fits_the_view(self):
        window = make_window(self)
        bar = window.bar
        window.show()
        self.assertEqual([[w.defaultAction().iconText() for w in widgets if w in bar.buttons.values()]
                          for _, widgets in bar.islands],
                         [["Transform selected", "Transform scene"],
                          ["Rectangle select", "Circle select", "Sphere select", "Area select", "Delete selected",
                           "Keep selected", "Align visible to selected", "Locally Align selected", "Merge visible",
                           "Clean-up Surface under Markers", "Resample visible"],
                          ["Build Mesh"], ["Smooth Mesh", "Simplify Mesh"]])
        widths = []
        for height in 800, 600, 400, 800:
            window.resize(1280, height)
            self.qt.processEvents()
            self.assertTrue(window.view.rect().contains(bar.geometry()))
            islands = [island for island, _ in bar.islands]
            buttons = list(bar.buttons.values())
            for widgets, inside in (islands, bar.rect()), (buttons, None):
                for i, widget in enumerate(widgets):
                    self.assertTrue((inside or widget.parent().rect()).contains(widget.geometry()))
                    self.assertFalse(any(widget.geometry().intersects(w.geometry()) for w in widgets[:i]
                                         if w.parent() is widget.parent()))
            widths.append(bar.width())
        self.assertEqual(widths[0], widths[3])
        self.assertLess(widths[0], widths[1])
        self.assertLess(widths[1], widths[2])


class LicenseTest(unittest.TestCase):
    def test_every_requirement_is_listed(self):
        window = make_window(self)
        from gitterknecht import app

        text = app.LicenseDialog(window).text.toPlainText().lower()
        for name in (ROOT / "requirements.txt").read_text().split():
            self.assertIn(name.split("-")[0].lower(), text.split("all libraries")[1].split("=====")[0])
        self.assertIn("gnu lesser general public license", text)


class CancelTest(unittest.TestCase):
    def test_cancel(self):
        """With a real worker process."""
        window = make_window(self)
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from gitterknecht import app

        def wait(condition, ms):
            end = time.monotonic() + ms / 1000
            while not condition() and time.monotonic() < end:
                QTest.qWait(10)
            return condition()

        window.show()
        results = []
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(app.QMessageBox, "warning") as warning:
            partial = [Path(tmp, "file"), Path(tmp, "folder"), Path(tmp, "missing")]
            partial[0].write_bytes(b"abc")
            partial[1].mkdir()
            (partial[1] / "file").write_bytes(b"abc")
            window.run("Sleeping…", results.append, time.sleep, 60, partial=partial)
            self.assertFalse(window.dialog.isVisible())
            self.assertTrue(wait(window.dialog.isVisible, 5000))
            self.assertTrue(window.dialog.isModal())
            self.assertEqual(window.dialog.label.text(), "Sleeping…")
            QTest.keyClick(window.dialog, Qt.Key.Key_Escape)  # the same as the button
            self.assertFalse(window.dialog.button.isEnabled())
            self.assertTrue(wait(lambda: not window.dialog.isVisible(), 10000))
            self.assertFalse(window.busy)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            self.assertEqual(window.message.text(), "Cancelled.")

            def second(result):  # a job of several steps keeps the dialog
                results.append(result)
                window.run("Second…", results.append, abs, -2)

            window.run("First…", second, abs, -1)
            window.dialog.show()
            self.assertTrue(wait(lambda: len(results) == 1, 20000))
            QTest.qWait(1)
            self.assertTrue(window.dialog.isVisible() or len(results) == 2)
            self.assertTrue(wait(lambda: len(results) == 2 and not window.dialog.isVisible(), 20000))
            self.assertEqual(results, [1, 2])
            warning.assert_not_called()


    def test_quit_deletes_incomplete_files(self):
        window = make_window(self)
        from gitterknecht import app
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(app.QMessageBox, "question", return_value=app.QMessageBox.StandardButton.Yes):
            partial, done = Path(tmp, "Project_1.part"), mock.Mock()
            partial.mkdir()
            window.run("Sleeping…", done, time.sleep, 60, partial=[partial])
            self.assertTrue(window.close())
            self.assertFalse(window.busy)
            self.assertFalse(partial.exists())
            done.assert_not_called()

    def test_work_after_worker_died(self):
        window = make_window(self)
        from PySide6.QtTest import QTest
        from gitterknecht import app
        results = []

        def run(*args):
            window.run("Working…", results.append, *args)
            end = time.monotonic() + 20
            while window.busy and time.monotonic() < end:
                QTest.qWait(10)

        with mock.patch.object(app.QMessageBox, "warning") as warning:
            run(os._exit, 1)
            warning.assert_called_once()
            run(abs, -1)
            warning.assert_called_once()
        self.assertEqual(results, [1])


class ErrorTest(unittest.TestCase):
    def test_unexpected_error_is_shown(self):
        make_window(self)
        from gitterknecht import app
        shown = []

        def fail():
            try:
                raise PermissionError("no access")
            except PermissionError:
                app.show_error(*sys.exc_info())

        def box(message):
            shown.append((message.text(), message.detailedText()))
            fail()  # a second error while the message is open

        with mock.patch.object(sys, "__excepthook__") as console, mock.patch.object(app.QMessageBox, "exec", box):
            for count in 1, 2:  # later errors are shown again
                fail()
                self.assertEqual((len(shown), console.call_count), (count, 2 * count))
        self.assertEqual(shown[0][0], "Unexpected error: no access")
        self.assertIn("in fail", shown[0][1])


class BrushTest(unittest.TestCase):
    def test_paint_and_delete(self):
        window = make_window(self)
        from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
        from PySide6.QtGui import QMouseEvent, QWheelEvent
        from gitterknecht import app

        view, left, none = window.view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
        shift = Qt.KeyboardModifier.ShiftModifier
        view.resize(801, 601)
        view.brush.resize(view.size())
        grid = np.stack(np.meshgrid(np.linspace(-9, 9, 150), np.linspace(-9, 9, 150), [0]), -1).reshape(-1, 3)
        window.change([app.Layer("a", grid.astype("f4"), np.tile(np.float32([0, 0, 1]), (len(grid), 1)), 0.1,
                                 app.COLORS[0])])
        view.setCameraPosition(distance=30, elevation=90, azimuth=-90)

        def mouse(kind, x, y, modifiers=none):
            handler = {QEvent.Type.MouseButtonPress: view.mousePressEvent, QEvent.Type.MouseMove: view.mouseMoveEvent,
                       QEvent.Type.MouseButtonRelease: view.mouseReleaseEvent}[kind]
            handler(QMouseEvent(kind, QPointF(x, y), QPointF(x, y), left, left, modifiers))

        def paint(*path, modifiers=none):
            mouse(QEvent.Type.MouseButtonPress, *path[0], modifiers)
            for p in path[1:]:
                mouse(QEvent.Type.MouseMove, *p, modifiers)
            mouse(QEvent.Type.MouseButtonRelease, *path[-1], modifiers)
            return window.selection[window.layers[0]].copy()

        def wheel(delta, modifiers):
            view.wheelEvent(QWheelEvent(QPointF(400, 300), QPointF(400, 300), QPoint(), QPoint(0, delta),
                                        Qt.MouseButton.NoButton, modifiers, Qt.ScrollPhase.NoScrollPhase, False))

        window.select_action.setChecked(True)
        window.brush_action.setChecked(True)
        self.assertEqual((view.selecting, view.brushing), (False, True))

        # on screen, one pixel is the same distance everywhere, as the camera looks straight down
        pixel = 2 * 30 * np.tan(np.radians(view.opts["fov"] / 2)) / view.width()
        distance = np.linalg.norm(grid[:, :2], axis=1) / pixel
        dot = paint((400.5, 300.5))
        self.assertTrue(dot[distance < view.brush.radius - 2].all())
        self.assertFalse(dot[distance > view.brush.radius + 2].any())
        self.assertGreater(dot.sum(), 10)

        line = paint((300, 200), (500, 200))
        self.assertFalse((line & dot).any())
        np.testing.assert_array_equal(paint((400.5, 300.5), modifiers=shift), line | dot)
        ctrl = Qt.KeyboardModifier.ControlModifier
        np.testing.assert_array_equal(paint((400.5, 300.5), modifiers=ctrl), line)
        paint((400.5, 300.5), modifiers=shift)

        radius, zoom = view.brush.radius, view.opts["distance"]
        wheel(120, shift)
        self.assertGreater(view.brush.radius, radius)
        self.assertEqual(view.opts["distance"], zoom)
        wheel(-100000, shift)
        self.assertEqual(view.brush.radius, 2)
        wheel(120, none)
        self.assertEqual(view.brush.radius, 2)
        self.assertLess(view.opts["distance"], zoom)

        window.trim(False)
        np.testing.assert_array_equal(window.layers[1].points, grid[~(line | dot)].astype("f4"))
        window.brush_action.setChecked(False)
        self.assertEqual((view.selecting, view.brushing), (False, False))

    def test_sphere(self):
        window = make_window(self)
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtGui import QVector3D
        from gitterknecht import app

        view, left, none = window.view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
        window.show()
        window.sphere_action.setChecked(True)
        self.assertIs(view.brush, view.sphere)
        floor = np.stack(np.meshgrid(np.linspace(-9, 9, 150), np.linspace(-9, 9, 150), [0]), -1).reshape(-1, 3)
        points = np.float32([[0, 0, 5], [0.05, 0, 5], [4, 0, 5], *floor])  # three floating points above the floor
        window.change([app.Layer("a", points, np.tile(np.float32([0, 0, 1]), (len(points), 1)), 0.1, app.COLORS[0])])

        def pixel(point):
            x, y, _ = view.on_screen(np.float32([point]))
            return QPoint(int(x[0]), int(y[0]))

        def selected():
            return window.selection[window.layers[0]]

        for orthographic in False, True:
            view.set_orthographic(orthographic)
            view.setCameraPosition(pos=QVector3D(0, 0, 0), distance=30, elevation=90, azimuth=-90)  # looks down
            QTest.mouseClick(view, left, none, pixel(points[0]) + QPoint(3, 0))
            self.assertEqual(np.flatnonzero(selected()).tolist(), [0, 1])  # not the floor
            QTest.mouseClick(view, left, Qt.KeyboardModifier.ShiftModifier, pixel(points[2]))
            self.assertEqual(np.flatnonzero(selected()).tolist(), [0, 1, 2])
            QTest.mouseClick(view, left, Qt.KeyboardModifier.ControlModifier, pixel(points[0]))
            self.assertEqual(np.flatnonzero(selected()).tolist(), [2])

            QTest.mouseClick(view, left, none, pixel((-5, 0, 0)))  # only the floor is there
            radius = view.brush.radius * (view.pixelSize(QVector3D(-5, 0, 0)))
            distance = np.linalg.norm(points - view.sphere.centers[0], axis=1)
            self.assertTrue(selected()[distance < 0.9 * radius].all())
            self.assertFalse(selected()[distance > 1.01 * radius].any())

            QTest.mousePress(view, left, none, pixel((-5, 0, 0)))  # a fast drag leaves no gaps
            QTest.mouseMove(view, pixel((-5, 5, 0)))
            self.assertFalse(view.grab().isNull())  # draws the stroke
            QTest.mouseRelease(view, left, none, pixel((-5, 5, 0)))
            line = (np.abs(points[:, 0] + 5) < 0.3 * radius) & (points[:, 1] > 0) & (points[:, 1] < 5)
            self.assertTrue(selected()[line].all())
            self.assertFalse(selected()[:3].any())

        for outside in (-500, -500), (1, 1), (10000, 100):
            self.assertIsNone(view.snap(QPointF(*outside)))
        QTest.mouseClick(view, left, none, QPoint(1, 1))  # nothing near: an empty selection, and no turned view
        self.assertFalse(selected().any())

        window.select_action.setChecked(True)
        for modifiers, corners, rest in ((none, ((-20, 20, 0), (20, -20, 0)), len(points)),
                                         (Qt.KeyboardModifier.ControlModifier, ((-20, 20, 0), (0, -20, 0)), len(points) / 2)):
            QTest.mousePress(view, left, modifiers, pixel(corners[0]))
            QTest.mouseMove(view, pixel(corners[1]))
            QTest.mouseRelease(view, left, modifiers, pixel(corners[1]))
            self.assertAlmostEqual(selected().sum(), rest, delta=200)
        window.change([])
        self.assertIsNone(view.snap(QPointF(pixel((0, 0, 0)))))


class PickTest(unittest.TestCase):
    def test_click_highlights_layer(self):
        window = make_window(self)
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtGui import QVector3D
        from PySide6.QtTest import QTest
        from gitterknecht import app

        view, left, none = window.view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
        window.show()

        def layer(name, points, triangles=None, **more):
            points = np.float32(points)
            return app.Layer(name, points, np.tile(np.float32([0, 0, 1]), (len(points), 1)), 0.1, app.COLORS[0], triangles,
                             **more)

        floor = np.stack(np.meshgrid(np.linspace(-9, 9, 150), np.linspace(-9, 9, 150), [0]), -1).reshape(-1, 3)
        # one large tilted triangle, whose corners are far from the clicks; the cloud is above its low end
        mesh = layer("mesh", [[-8, -6, 1], [-8, 6, 1], [4, 0, 7]], np.int32([[0, 1, 2]]))
        window.change([layer("floor", floor), layer("above", [[-6, 0, 3]]), mesh,
                       layer("hidden", [[7, 0, 5]], visible=False)])

        def click(point, offset=0):
            x, y, _ = view.on_screen(np.float32([point]))
            QTest.mouseClick(view, left, none, QPoint(int(x[0]) + offset, int(y[0])))
            return [x.name for x in window.highlighted()]

        for orthographic in False, True:
            view.set_orthographic(orthographic)
            view.setCameraPosition(pos=QVector3D(0, 0, 0), distance=30, elevation=90, azimuth=-90)  # looks down
            self.assertEqual(click((7, 0, 0)), ["floor"])
            self.assertEqual(click((-3, 0, 3.5)), ["mesh"])  # not the floor behind it
            self.assertEqual(click((-6, 0, 3), 2), ["above"])
            self.assertEqual(list(window.boxes), window.highlighted())
            self.assertEqual(click((7, 0, 5)), ["floor"])
            click((-3, 0, 3.5))
            view.setCameraPosition(elevation=-90)  # from below, the floor is in front
            self.assertEqual(click((-3, 0, 0)), ["floor"])

        view.setCameraPosition(elevation=90)
        click((-3, 0, 3.5))
        QTest.mouseClick(view, left, none, QPoint(1, 1))  # nothing there
        self.assertEqual((window.highlighted(), window.boxes), ([], {}))
        window.change(list(window.layers))
        self.assertEqual(window.highlighted(), [])  # also after the list was filled again
        click((-3, 0, 3.5))
        x, y, _ = view.on_screen(np.float32([[7, 0, 0]]))
        spot = QPoint(int(x[0]), int(y[0]))
        QTest.mousePress(view, left, none, spot)  # turning the view is no click, even if it ends where it began
        QTest.mouseMove(view, spot + QPoint(60, 0))
        QTest.mouseMove(view, spot)
        QTest.mouseRelease(view, left, none, spot)
        self.assertEqual(window.highlighted(), [mesh])
        window.brush_action.setChecked(True)
        self.assertEqual(click((7, 0, 0)), ["mesh"])
        window.brush_action.setChecked(False)
        self.assertEqual(click((7, 0, 0)), ["floor"])
        window.mesh_action.setChecked(False)
        self.assertEqual(click((-3, 0, 0)), ["floor"])
        window.change([])
        self.assertEqual(click((0, 0, 0)), [])


class OutlineTest(unittest.TestCase):
    def test_lines_to_mouse(self):
        window = make_window(self)
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QImage
        from gitterknecht import app

        window.outline_action.setChecked(True)
        self.assertTrue(window.view.hasMouseTracking())
        outline = window.view.outline
        outline.resize(200, 200)

        def drawn(*corners):
            """Share of the pixels drawn on the lines first corner - mouse, second corner - mouse, first - second."""
            outline.stroke = [QPointF(*c) for c in corners]
            image = QImage(200, 200, QImage.Format.Format_ARGB32)
            image.fill(0)
            with mock.patch.object(app.QCursor, "pos", return_value=outline.mapToGlobal(QPoint(150, 150))):
                outline.render(image, QPoint(), renderFlags=app.QWidget.RenderFlag(0))
            lines = ([(x, 150) for x in range(60, 140)], [(150, y) for y in range(60, 140)],
                     [(x, 200 - x) for x in range(60, 140)])
            return [np.mean([max(image.pixelColor(x + i, y + j).alpha() for i in (-1, 0) for j in (-1, 0)) > 100
                             for x, y in line]) for line in lines]

        self.assertEqual(drawn(), [0, 0, 0])
        first, second, between = drawn((50, 150))
        self.assertTrue(0.2 < first < 0.95, first)  # dotted
        self.assertEqual((second, between), (0, 0))
        first, second, between = drawn((50, 150), (150, 50))
        self.assertTrue(0.2 < first < 0.95 and 0.2 < second < 0.95, (first, second))
        self.assertEqual(between, 1)
        window.outline_action.setChecked(False)
        self.assertFalse(window.view.hasMouseTracking())

    def test_click_corners(self):
        window = make_window(self)
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from gitterknecht import app

        view, left = window.view, Qt.MouseButton.LeftButton
        shift, none = Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.NoModifier
        window.show()
        window.activateWindow()
        self.assertTrue(QTest.qWaitForWindowActive(window))
        grid = np.stack(np.meshgrid(np.linspace(-9, 9, 150), np.linspace(-9, 9, 150), [0]), -1).reshape(-1, 3)
        window.change([app.Layer("a", grid.astype("f4"), np.tile(np.float32([0, 0, 1]), (len(grid), 1)), 0.1,
                                 app.COLORS[0])])
        view.setCameraPosition(distance=30, elevation=90, azimuth=-90)  # looks down: x is right, y is up
        pixel = 2 * 30 * np.tan(np.radians(view.opts["fov"] / 2)) / view.width()
        x = view.width() / 2 + grid[:, 0] / pixel
        y = view.height() / 2 - grid[:, 1] / pixel
        x0, y0 = view.width() // 2, view.height() // 2
        camera = dict(view.opts)

        def corners(*offsets):
            for dx, dy in offsets:
                QTest.mouseClick(view, left, shift, QPoint(x0 + dx, y0 + dy))

        def release():
            QTest.keyRelease(app.QApplication.focusWidget(), Qt.Key.Key_Shift)

        QTest.keyClick(window, Qt.Key.Key_R)
        corners((0, 0), (100, 0), (0, 100))  # a triangle, so a bounding box would be wrong
        self.assertEqual(window.selection, {})
        self.assertFalse(view.grab().isNull())  # draws the outline
        QTest.mousePress(view, left, shift, QPoint(x0, y0 + 50))
        QTest.mouseMove(view, QPoint(x0 + 30, y0 + 50))
        QTest.mouseRelease(view, left, shift, QPoint(x0 + 30, y0 + 50))
        self.assertEqual({k: view.opts[k] for k in ("azimuth", "elevation")},
                         {k: camera[k] for k in ("azimuth", "elevation")})
        release()
        selected = window.selection[window.layers[0]]
        inner = np.minimum(np.minimum(x - x0, y - y0), (100 - (x - x0) - (y - y0)) / 2 ** 0.5)  # distance to the edge
        self.assertGreater(selected.sum(), 10)
        self.assertTrue(selected[inner > 2].all())
        self.assertFalse(selected[inner < -2].any())
        self.assertEqual(view.outline.stroke, [])
        ctrl = Qt.KeyboardModifier.ControlModifier
        for dx, dy in (-5, -5), (110, -5), (-5, 110):
            QTest.mouseClick(view, left, ctrl, QPoint(x0 + dx, y0 + dy))
        QTest.keyRelease(app.QApplication.focusWidget(), Qt.Key.Key_Control)
        self.assertLess(window.selection[window.layers[0]].sum(), 0.2 * selected.sum())
        corners((0, 0), (100, 0), (0, 100))
        release()
        selected = window.selection[window.layers[0]]
        release()  # Shift without corners keeps the selection
        self.assertIs(window.selection[window.layers[0]], selected)

        QTest.mouseClick(view, left, none, QPoint(x0, y0))  # without Shift
        self.assertEqual(view.outline.stroke, [])
        corners((0, 0), (50, 0), (0, 50))
        QTest.keyClick(view, Qt.Key.Key_Escape, shift)
        self.assertFalse(view.outlining)
        release()
        self.assertIs(window.selection[window.layers[0]], selected)
        QTest.keyClick(window, Qt.Key.Key_R)
        corners((0, 0), (50, 0), (0, 50))
        view.clearFocus()
        self.assertEqual(view.outline.stroke, [])


class OrthographicTest(unittest.TestCase):
    def test_select_and_scale(self):
        window = make_window(self)
        from PySide6.QtCore import QRect
        from PySide6.QtGui import QVector3D

        view = window.view
        view.resize(801, 601)
        view.setCameraPosition(distance=30, elevation=90, azimuth=-90)  # looks down from z = 30
        points = np.float32([[5, 0, 0], [5, 0, -30], [5, 0, 15], [5, 0, 40], [8, 0, 0]])
        pixel = view.pixelSize(QVector3D(0, 0, 0))
        area = QRect(round(400.5 + 5 / pixel) - 5, 295, 11, 11)  # around the first point
        self.assertEqual(view.inside(points, area).tolist(), [True, False, False, False, False])

        orthographic, perspective = next(
            m for m in window.menuBar().actions() if m.text() == "&View").menu().actions()[:2]
        self.assertTrue(perspective.isChecked())
        orthographic.trigger()
        self.assertFalse(perspective.isChecked())
        self.assertEqual(view.inside(points, area).tolist(), [True, True, True, True, False])
        self.assertAlmostEqual(view.pixelSize(QVector3D(0, 0, 15)), pixel)
        perspective.trigger()
        self.assertEqual(view.inside(points, area).tolist(), [True, False, False, False, False])

    def test_axis_cross(self):
        window = make_window(self)
        from PySide6.QtGui import QAction

        toggle = next(a for a in window.findChildren(QAction) if a.text() == "Axis cross")
        self.assertTrue(toggle.isChecked() and window.view.axes.visible())
        self.assertNotIn(toggle, window.bar.actions())
        x, green, z = window.view.axes.pos[1:6:2]
        camera = window.view.cameraPosition()  # the default one
        self.assertTrue(x[0] * camera.x() > 0 and green[1] * camera.y() > 0 and z[2] * camera.z() > 0)
        self.assertTrue(green[1] < 0 and not green[[0, 2]].any())  # towards the camera of the front view
        window.draw()  # replaces the layers' items only
        self.assertIn(window.view.axes, window.view.items)
        toggle.trigger()
        self.assertFalse(window.view.axes.visible())

    def test_depth_colors(self):
        window = make_window(self)
        from PySide6.QtGui import QAction

        from gitterknecht import app

        for shader in app.scatter.SHADER_CORE, app.scatter.SHADER_LEGACY:  # an update of pyqtgraph may change its text
            source = shader[app.GL.GL_VERTEX_SHADER]
            self.assertIn("uniform vec2 u_bands", source)
            self.assertIn("v_color.rgb = depth_color(", source)
            self.assertIn("uniform float u_dot", source)
            self.assertIn("max(a_size, u_dot / gl_Position.w)", source)
        view = window.view
        view.resize(800, 600)
        view.setCameraPosition(distance=30)
        self.assertEqual(view.bands(), (30, 0))
        next(a for a in window.findChildren(QAction) if a.text().startswith("Depth colors")).trigger()
        width = 2 * 30 * np.tan(np.radians(view.opts["fov"] / 2))
        self.assertAlmostEqual(view.bands()[1], app.BAND * width / 800)
        view.setCameraPosition(distance=15)  # finer when zoomed in
        self.assertAlmostEqual(view.bands()[1], app.BAND * width / 1600)

    def test_dot_size(self):
        window = make_window(self)
        from PySide6.QtGui import QAction

        from gitterknecht import process

        grid = np.stack(np.meshgrid(np.arange(200), np.arange(200), [0]), -1).reshape(-1, 3).astype(np.float32) * 0.3
        self.assertAlmostEqual(process.point_spacing(grid), 0.3, delta=0.06)
        random = np.random.default_rng(0).permutation(grid)[::4]  # a quarter of the points: twice the distance
        self.assertAlmostEqual(process.point_spacing(random), 0.6, delta=0.12)
        self.assertEqual(process.point_spacing(grid[:8]), 0)
        view = window.view
        view.resize(800, 600)
        view.setCameraPosition(distance=30)
        pixels_per_mm = view.devicePixelRatioF() / view.pixelSize(view.opts["center"])
        self.assertAlmostEqual(view.dot_scale() / 30, pixels_per_mm, places=3)
        view.set_orthographic(True)
        self.assertAlmostEqual(view.dot_scale(), pixels_per_mm, places=3)
        toggle = next(a for a in window.findChildren(QAction) if a.text() == "Scale points with zoom")
        self.assertTrue(toggle.isChecked())
        self.assertNotIn(toggle, window.bar.actions())
        toggle.trigger()
        self.assertEqual(view.dot_scale(), 0)
        toggle.trigger()
        self.assertGreater(view.dot_scale(), 0)

    def test_numpad(self):
        window = make_window(self)
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        window.show()
        window.activateWindow()
        self.assertTrue(QTest.qWaitForWindowActive(window))
        num = Qt.KeyboardModifier.KeypadModifier
        ctrl = num | Qt.KeyboardModifier.ControlModifier
        for key, modifiers, right, up in (  # the axes that point right and up on the screen in Blender
                (Qt.Key.Key_1, num, (1, 0, 0), (0, 0, 1)), (Qt.Key.Key_1, ctrl, (-1, 0, 0), (0, 0, 1)),
                (Qt.Key.Key_3, num, (0, 1, 0), (0, 0, 1)), (Qt.Key.Key_3, ctrl, (0, -1, 0), (0, 0, 1)),
                (Qt.Key.Key_7, num, (1, 0, 0), (0, 1, 0)), (Qt.Key.Key_7, ctrl, (1, 0, 0), (0, -1, 0))):
            QTest.keyClick(window, key, modifiers)
            axes = np.array(window.view.viewMatrix().copyDataTo()).reshape(4, 4)[:2, :3]
            np.testing.assert_allclose(axes, [right, up], atol=1e-6)
        for on in True, False:
            QTest.keyClick(window, Qt.Key.Key_5, num)
            self.assertEqual(window.view.orthographic, on)


class MarkerTest(unittest.TestCase):
    def test_mesh(self):
        make_window(self)
        from gitterknecht import app

        markers = np.array([[1, 2, 3, 0, 0, -1, 6], [0, 0, 0, 0.6, 0.8, 0, 3]])
        vertices, triangles, colors = app.marker_mesh(markers)
        self.assertEqual((len(vertices), triangles.max()), (len(colors), len(vertices) - 1))
        black, white = vertices.reshape(2, 2, -1, 3)
        self.assertTrue((colors.reshape(2, -1, 4) == [[[0, 0, 0, 1]], [[1, 1, 1, 1]]]).all())
        for marker, b, w in zip(markers, black, white):
            position, normal, diameter = marker[:3], marker[3:6], marker[6]
            height = [(x - position) @ normal for x in (b, w)]
            np.testing.assert_allclose(np.ptp(height, axis=1), 0, atol=1e-5)  # flat
            self.assertTrue(0 < height[0][0] < height[1][0])  # so the black one covers the white one from behind
            np.testing.assert_allclose(np.linalg.norm(w - w.mean(0), axis=1), diameter / 2, rtol=1e-5)
            self.assertGreater(np.linalg.norm(b - b.mean(0), axis=1).min(), diameter / 2)

    def test_follow_layer(self):
        window = make_window(self)
        run_here(window)
        from gitterknecht import app

        with tempfile.TemporaryDirectory() as tmp:
            scan = Path(tmp, "Group_1", "Project_1")
            write_project(scan, np.random.default_rng(0))
            window.load([scan], 1, [])
            (scan / "frame0" / "marker.bin").write_bytes(b"")
            window.load([scan], 1, [])
        self.assertIn("markers", window.message.text())
        first, second = window.layers
        self.assertEqual((len(first.markers), len(second.markers)), (2, 0))

        self.assertEqual(list(window.marker_items), [first])
        self.assertIn(window.marker_items[first], window.view.items)
        self.assertTrue(window.marker_items[first].visible())
        window.marker_action.trigger()
        self.assertFalse(window.marker_items[first].visible())
        window.draw()
        self.assertFalse(window.marker_items[first].visible())
        window.marker_action.trigger()
        self.assertTrue(window.marker_items[first].visible())

        t = np.array([[0, 0, 1, 5], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1.0]])  # turns -Z towards -X
        before = first.markers.copy()
        moved = app.transformed(first, t)
        np.testing.assert_allclose(moved.markers[:, :7], [[-15, 0, 0, -1, 0, 0, 3], [-15, 0, -10, -1, 0, 0, 12]], atol=1e-12)
        np.testing.assert_array_equal(first.markers, before)  # undo shares the arrays

        window.list.setCurrentRow(0)
        window.drag_layers(app.QPointF(0, 0), app.QPointF(50, 0), False)
        shift = np.array(window.marker_items[first].transform().copyDataTo()).reshape(4, 4)
        self.assertGreater(np.abs(shift[:3, 3]).max(), 0)
        window.drop_layers()
        np.testing.assert_allclose(window.layers[0].markers[:, :3], before[:, :3] + shift[:3, 3], atol=1e-4)

        window.change([moved, second])
        window.merge()
        with mock.patch.object(app.MarkerDialog, "exec", return_value=0) as ask:
            window.remove_markers()
            self.assertEqual(len(window.layers), 3)  # cancelled
            ask.return_value = 1
            with mock.patch.object(window, "run") as run:
                window.remove_markers()
                np.testing.assert_array_equal(run.call_args.args[-4], moved.markers)
                self.assertEqual(run.call_args.args[-3:], (1, 2, 0.75))
            self.assertTrue(window.marker_action.isChecked())
            window.remove_markers()
            self.assertFalse(window.marker_action.isChecked())
            self.assertFalse(window.marker_items[window.layers[-1]].visible())
            self.assertEqual(window.layers[-1].parents, (window.layers[-2].id,))
            self.assertEqual([x.visible for x in window.layers], [False, False, False, True])
            window.change([second])
            ask.reset_mock()
            window.remove_markers()
            ask.assert_not_called()
            self.assertIn("no markers", window.message.text())
            window.undo()
        with mock.patch.object(app.MeshDialog, "exec", return_value=0) as ask:
            window.mesh()
            self.assertEqual(len(window.layers), 4)  # cancelled

        def without_repair(dialog):
            dialog.repair.setChecked(False)
            return 1

        with mock.patch.object(app.MeshDialog, "exec", without_repair):
            with mock.patch.object(window, "run") as run:
                window.mesh()
                self.assertEqual(run.call_args.args[-2:], (0, 1))
            window.mesh()
        window.smooth()
        window.simplify()
        self.assertEqual(len(window.layers), 7)
        for layer in window.layers[2:]:
            np.testing.assert_array_equal(layer.markers, moved.markers)
        self.assertEqual(list(window.marker_items), window.layers[-1:])

        def choose(dialog):
            has_markers = bool(len(window.clouds()[0].markers))
            self.assertEqual((dialog.repair.isEnabled(), dialog.repair.isChecked()), (has_markers, has_markers))
            return 1

        window.marker_action.setChecked(True)
        with (mock.patch.object(app.MeshDialog, "exec", choose),
              mock.patch.object(app.MarkerDialog, "exec") as ask):
            window.change([moved])
            window.mesh()
            ask.assert_not_called()
            cloud, cleaned, mesh = window.layers
            self.assertEqual((cleaned.name, mesh.name), ("Cleaned up", "Mesh"))
            self.assertEqual((cleaned.parents, mesh.parents), ((cloud.id,), (cleaned.id,)))
            self.assertEqual([x.visible for x in window.layers], [False, False, True])
            self.assertFalse(window.marker_action.isChecked())
            window.change([second])  # has no markers
            window.mesh()
            self.assertEqual([x.name for x in window.layers], [second.name, "Mesh"])

    def test_select_and_delete(self):
        window = make_window(self)
        from gitterknecht import app

        window.view.resize(400, 300)
        window.view.setCameraPosition(distance=60, elevation=90, azimuth=-90)  # looks down: x is right
        points = np.float32([[-10, 0, 0], [10, 0, 0], [10, 5, 0]])
        up = np.tile(np.float32([0, 0, 1]), (3, 1))
        markers = app.with_origin(np.array([[-10, 0, 0, 0, 0, 1, 3], [10, 0, 0, 0, 0, 1, 3.0]]))
        raw = app.Layer("raw", points, up, 1, app.COLORS[0], visible=False, source=Path("raw"), markers=markers)
        t = np.eye(4)
        t[1, 3] = 2
        # moved after it was made from the raw cloud, like a trimmed cloud that was aligned
        cloud = app.transformed(app.Layer("cloud", points, up, 1, app.COLORS[0], parents=(raw.id,), markers=markers), t)
        mesh = app.Layer("mesh", points, up, 1, app.COLORS[0], np.int32([[0, 1, 2]]), parents=(cloud.id,),
                         markers=cloud.markers)
        layers = [raw, cloud, mesh]
        window.change(layers)
        right, everything = app.QRect(200, 0, 200, 300), app.QRect(0, 0, 400, 300)
        none, ctrl = app.Qt.KeyboardModifier.NoModifier, app.Qt.KeyboardModifier.ControlModifier

        window.mesh_action.setChecked(False)
        self.assertEqual([window.items[x].visible() for x in (cloud, mesh)], [True, False])
        window.mesh_action.setChecked(True)
        window.select(everything, none)
        self.assertEqual((window.selection[cloud].sum(), window.marker_selection[mesh].sum()), (3, 2))
        window.point_action.setChecked(False)  # what is hidden must not be deleted
        self.assertEqual([window.items[x].visible() for x in (cloud, mesh)], [False, True])
        self.assertEqual((window.selection, len(window.marker_selection)), ({}, 2))
        window.select(everything, none)
        window.select(app.QRect(0, 0, 200, 300), ctrl)
        self.assertEqual(window.selection, {})
        np.testing.assert_array_equal(window.marker_selection[mesh], [False, True])
        colors = window.marker_items[mesh].opts["meshdata"].vertexColors().reshape(2, 2, -1, 4)
        np.testing.assert_allclose(colors[:, :, 0, :3], [[[0, 0, 0], [1, 0.15, 0.1]], [[1, 1, 1], [1, 1, 1]]], rtol=1e-6)

        window.trim(True)  # only for points
        self.assertEqual(window.layers, layers)
        window.trim(False)
        self.assertEqual([x.id for x in window.layers], [x.id for x in layers])  # no checkpoint
        for before, after in zip(layers, window.layers):  # also the hidden and moved ones
            self.assertIs(after.points, before.points)
            np.testing.assert_array_equal(after.markers, before.markers[:1])
        window.undo()
        self.assertEqual(window.layers, layers)

        spot = window.view.on_screen(cloud.markers[1:, :3])
        snapped = window.view.snap(app.QPointF(spot[0][0], spot[1][0]))  # the sphere select finds markers without points
        np.testing.assert_allclose(snapped, cloud.markers[1, :3])

        window.point_action.setChecked(True)
        window.marker_action.setChecked(False)
        window.select(right, none)
        self.assertEqual(window.marker_selection, {})
        window.marker_action.setChecked(True)
        window.select(right, none)
        window.trim(False)
        self.assertEqual([len(x.points) for x in window.layers], [3, 3, 3, 1])
        self.assertEqual([len(x.markers) for x in window.layers], 4 * [1])
        window.undo()  # points and markers at once
        self.assertEqual(window.layers, layers)


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        self.window = make_window(self)
        run_here(self.window)
        rng = np.random.default_rng(0)
        self.layers = []
        for name in "ab":
            self.layers.append(self.cloud(name, rng))
        self.window.change(self.layers)

    def cloud(self, name, rng, **values):
        from gitterknecht import app
        normals = rng.normal(size=(3000, 3))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        return app.Layer(name, (10 * normals).astype("f4"), normals.astype("f4"), 0.5, app.COLORS[0],
                         source=Path(name), **values)

    def trim(self, layer, count):
        """Delete the first points of a layer. Like a real selection, this covers all visible clouds."""
        self.window.selection = {x: np.arange(len(x.points)) < (count if x is layer else 0)
                                 for x in self.window.clouds()}
        self.window.trim(False)

    def names(self, visible=None):
        return [x.name for x in self.window.layers if visible is None or x.visible == visible]

    def test_edits(self):
        window = self.window
        self.trim(window.layers[0], 10)
        self.assertEqual(self.names(), ["a", "b", "a edited"])  # b lost no points, so it needs no copy
        self.assertEqual(self.names(visible=False), ["a"])
        self.assertIs(window.layers[0].points, self.layers[0].points)
        self.assertEqual(window.list.currentRow(), 2)
        self.trim(window.layers[2], 10)  # the same copy
        self.assertEqual([len(x.points) for x in window.layers], [3000, 3000, 2980])
        window.undo()
        self.assertEqual(len(window.layers[2].points), 2990)
        window.undo()
        self.assertEqual(window.layers, self.layers)

        self.trim(window.layers[0], 10)
        window.merge()
        self.assertEqual(self.names(visible=True), ["Merged"])
        self.trim(window.layers[3], 10)
        self.assertEqual(self.names(), ["a", "b", "a edited", "Merged", "Merged edited"])
        b, edited, merged, last = window.layers[1:]
        self.assertEqual((merged.parents, last.parents), ((b.id, edited.id), (merged.id,)))

        window.list.item(4).setCheckState(window.list.item(0).checkState())  # hide
        window.list.item(2).setCheckState(window.list.item(1).checkState().Checked)
        self.trim(window.layers[2], 5)  # the merged cloud was made from it, so it stays
        self.assertEqual(self.names()[5:], ["a edited 2"])
        self.assertEqual(window.layers[5].parents, (edited.id,))
        self.assertEqual(len(window.layers[2].points), 2990)

        from gitterknecht import app
        yes, no = app.QMessageBox.StandardButton.Yes, app.QMessageBox.StandardButton.No
        window.list.setCurrentRow(2)
        before = window.layers
        with mock.patch.object(app.QMessageBox, "question", return_value=no):
            window.remove()
        self.assertIs(window.layers, before)
        with mock.patch.object(app.QMessageBox, "question", return_value=yes):
            window.remove()
            self.assertEqual(window.layers[2].parents, (b.id, self.layers[0].id))
            self.assertEqual(window.layers[4].parents, (self.layers[0].id,))
            window.undo()
            window.list.clearSelection()
            for row in 2, 3:  # a edited, and Merged which was made from it
                window.list.item(row).setSelected(True)
            window.remove()
        self.assertEqual(self.names(), ["a", "b", "Merged edited", "a edited 2"])
        self.assertEqual(window.layers[2].parents, (b.id, self.layers[0].id))

    def test_resample(self):
        from gitterknecht import app
        window = self.window
        with mock.patch.object(app.QInputDialog, "getDouble", return_value=(1.5, False)):
            window.resample()
        self.assertEqual(window.layers, self.layers)
        with mock.patch.object(app.QInputDialog, "getDouble", return_value=(1.5, True)):
            window.resample()
        self.assertEqual(self.names(visible=True), ["Resampled"])
        a, b, resampled = window.layers
        self.assertIs(a.points, self.layers[0].points)
        self.assertEqual((resampled.parents, resampled.voxel), ((a.id, b.id), 1.5))
        self.assertLess(len(resampled.points), 3000)
        window.undo()
        self.assertEqual(window.layers, self.layers)

    def test_delete_shows_parents(self):
        from gitterknecht import app
        window = self.window
        self.trim(window.layers[0], 10)
        window.merge()
        yes = app.QMessageBox.StandardButton.Yes
        for rows, visible in (((2,), ["Merged"]),  # a edited is hidden, so nothing needs a replacement
                              ((3,), ["b", "a edited"]),
                              ((2, 3), ["a", "b"])):  # a edited is deleted too, so a takes its place
            with self.subTest(rows), mock.patch.object(app.QMessageBox, "question", return_value=yes):
                window.list.clearSelection()
                for row in rows:
                    window.list.item(row).setSelected(True)
                window.remove()
                self.assertEqual(self.names(visible=True), visible)
                window.undo()
                self.assertEqual(self.names(visible=True), ["Merged"])

    def test_ram(self):
        from gitterknecht import app

        window = self.window
        points = np.zeros((1_000_000, 3), np.float32)
        cloud = app.Layer("cloud", points, points.copy(), 1, app.COLORS[0], markers=np.ones((1, 10)))
        mesh = app.Layer("mesh", points.copy(), points.copy(), 1, app.COLORS[0], np.zeros((2_000_000, 3), np.int32))
        smooth = app.Layer("smooth", points.copy(), points.copy(), 1, app.COLORS[0], mesh.triangles, visible=False)
        window.change([cloud, mesh, smooth])

        def shown():
            return [window.list.item(i).text().split("\n")[1] for i in range(window.list.count())]

        # The visible ones need more for drawing.
        self.assertEqual(shown(), ["1,000,000 points, 40 MB", "2,000,000 triangles, 112 MB", "2,000,000 triangles, 48 MB"])
        window.list.item(1).setCheckState(app.Qt.CheckState.Unchecked)
        self.assertEqual(shown(), ["1,000,000 points, 40 MB", "2,000,000 triangles, 48 MB", "2,000,000 triangles, 48 MB"])
        with mock.patch.object(app.estimate, "MAX_DRAWN", 500_000):
            window.draw()
        self.assertEqual(shown()[0], "1,000,000 points, 38 MB")  # a copy of half of the points, and their colors

    def test_double_click_shows_checkpoint(self):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from gitterknecht import app

        def double_click(row, x):
            rect = layers.visualItemRect(layers.item(row))
            pos = QPoint(rect.left() + app.GUTTER + x, rect.center().y())
            for event in QTest.mouseClick, QTest.mouseDClick, QTest.mouseRelease:  # what a real mouse sends
                event(layers.viewport(), Qt.MouseButton.LeftButton, pos=pos)

        window, layers = self.window, self.window.list
        layers.resize(300, 400)
        self.trim(window.layers[0], 10)
        window.merge()
        self.trim(window.layers[3], 10)
        for row in range(5):  # a, b, a edited, Merged, Merged edited
            layers.item(row).setCheckState(Qt.CheckState.Checked)
        double_click(0, 10)  # the checkbox, which Qt toggles once
        self.assertEqual(self.names(visible=False), ["a"])
        layers.item(0).setCheckState(Qt.CheckState.Checked)
        window.busy = True
        double_click(3, 60)
        window.busy = False
        self.assertEqual(self.names(visible=False), [])
        double_click(2, 60)
        self.assertEqual(self.names(visible=True), ["b", "a edited"])  # b is not in the chain of a edited
        double_click(4, 60)
        self.assertEqual(self.names(visible=True), ["Merged edited"])
        double_click(0, 60)
        self.assertEqual(self.names(visible=True), ["a"])

    def test_delete_key(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from gitterknecht import app

        window = self.window
        window.show()
        window.activateWindow()
        self.assertTrue(QTest.qWaitForWindowActive(window))
        yes = app.QMessageBox.StandardButton.Yes
        with mock.patch.object(app.QMessageBox, "question", return_value=yes) as question, \
                mock.patch.object(window, "trim") as trim:
            window.view.setFocus()
            QTest.keyClick(window.view, Qt.Key.Key_Delete)  # locked, as nothing is selected
            self.assertEqual((trim.call_count, question.call_count), (0, 0))
            window.selection = {window.layers[0]: np.arange(3000) < 10}
            window.draw()
            QTest.keyClick(window.view, Qt.Key.Key_Delete)
            self.assertEqual((trim.call_count, question.call_count), (1, 0))
            window.list.setFocus()
            QTest.keyClick(window.list, Qt.Key.Key_Delete, Qt.KeyboardModifier.ShiftModifier)  # Keep selected
            self.assertEqual((trim.call_count, question.call_count), (2, 0))
            window.busy = True
            QTest.keyClick(window.list, Qt.Key.Key_Delete)
            window.busy = False
            self.assertEqual((question.call_count, self.names()), (0, ["a", "b"]))
            window.list.selectAll()
            QTest.keyClick(window.list, Qt.Key.Key_Delete)
            self.assertEqual((trim.call_count, question.call_count, self.names()), (2, 1, []))
        window.undo()
        self.assertEqual(window.layers, self.layers)

    def test_context_menu_and_export(self):
        from gitterknecht import app

        window = self.window
        pos = window.list.visualItemRect(window.list.item(0)).center()
        with mock.patch.object(app, "QMenu") as menu:
            window._layer_menu(app.QPoint(pos.x(), 10000))  # below the items
            window.busy = True
            window._layer_menu(pos)
            window.busy = False
            menu.assert_not_called()
            window._layer_menu(pos)
        entries = dict(call.args for call in menu.return_value.addAction.call_args_list)
        self.assertEqual(list(entries), ["Delete selected (Del)", "Export selected (Ctrl+E)"])

        window.list.selectAll()
        with tempfile.TemporaryDirectory() as tmp:
            files = [Path(tmp, f"{name}.xyz") for name in "ab"]
            with mock.patch.object(app.QFileDialog, "getSaveFileName",
                                   side_effect=[(str(f), "") for f in files]) as choose:
                entries["Export selected (Ctrl+E)"]()
            self.assertEqual([x.args[2] for x in choose.call_args_list], [str(Path.home() / "a"), str(Path(tmp, "b"))])
            other = make_window(self)  # after a restart
            self.assertEqual((other.export_dir, other.projects_dir), (Path(tmp), Path.home()))
            for file, layer in zip(files, self.layers):
                np.testing.assert_allclose(np.loadtxt(file)[:, :3], layer.points, atol=1e-3)
            self.assertEqual(sorted(Path(tmp).iterdir()), files)

            before = files[0].read_bytes()
            window.list.setCurrentRow(0)
            with (mock.patch.object(app.QFileDialog, "getSaveFileName", return_value=(str(files[0]), "")),
                  mock.patch.object(process, "save_cloud", side_effect=OSError("disk full")),
                  mock.patch.object(app.QMessageBox, "warning") as warning):
                window.export()
            warning.assert_called_once()
            self.assertEqual(files[0].read_bytes(), before)
            self.assertEqual(sorted(Path(tmp).iterdir()), files)

    def test_align_and_refine_in_place(self):
        t = np.eye(4)
        t[:3, 3] = 1, 2, 3
        from gitterknecht import app
        self.window.change([self.layers[0], app.replace(self.layers[1], color=app.COLORS[1])])
        shown, answer = [], 1
        with (mock.patch.object(process, "align_to", return_value=(t, 0.9)),
              mock.patch.object(app.AlignDialog, "exec", lambda dialog: shown.append(dialog) or answer)):
            for action, row in (self.window.align, 0), (self.window.refine, 1):
                self.window.list.setCurrentRow(row)
                before = self.window.layers
                action()
                a, b = self.window.layers
                self.assertIs(a, before[0])
                self.assertEqual((b.id, b.source, b.visible), (before[1].id, Path("b"), True))
                np.testing.assert_allclose(b.points, before[1].points + [1, 2, 3], atol=1e-5)
                self.window.undo()
                self.assertEqual(self.window.layers, before)

            def asked(row):
                self.window.list.setCurrentRow(row)
                before = self.window.layers
                self.window.align()
                self.assertIs(self.window.layers, before)
                self.assertEqual(shown[-1].mode.currentText(), "Geometry-based Alignment")
                return shown[-1].label.text()

            answer = 0
            a_stays = "Stays in place:\na (blue)\n\nMoved onto it:\nb (orange)"
            self.assertEqual(asked(0), a_stays)
            self.assertEqual(asked(1), "Stays in place:\nb (orange)\n\nMoved onto it:\na (blue)")
            hidden = app.replace(self.layers[0], name="c", id="c", visible=False)
            self.window.change(self.window.layers + [hidden])
            self.assertEqual(asked(2), a_stays)

    def test_hide_while_aligning(self):
        from gitterknecht import app
        t = np.eye(4)
        t[:3, 3] = 1, 2, 3

        def align_to(*_):
            self.window.list.item(1).setCheckState(app.Qt.CheckState.Unchecked)
            return t, 0.9

        with (mock.patch.object(process, "align_to", align_to),
              mock.patch.object(app.AlignDialog, "exec", lambda _: 1)):
            for action, row in (self.window.align, 0), (self.window.refine, 1):
                self.window.list.item(1).setCheckState(app.Qt.CheckState.Checked)
                self.window.list.setCurrentRow(row)
                before = self.window.layers[1].points
                action()
                self.assertFalse(self.window.layers[1].visible)
                np.testing.assert_allclose(self.window.layers[1].points, before + [1, 2, 3], atol=1e-5)

    def test_align_by_markers(self):
        from gitterknecht import app
        rng = np.random.default_rng(0)
        normals = rng.normal(size=(6, 3))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        markers = app.with_origin(np.column_stack((10 * normals, normals, np.full(6, 3))))
        a, b = (app.replace(x, markers=markers) for x in self.layers)
        t = np.eye(4)
        t[:3, 3] = 100, 0, 0

        def choose(dialog):
            dialog.mode.setCurrentText("Marker-based Alignment")
            return 1

        with (mock.patch.object(app.AlignDialog, "exec", choose),
              mock.patch.object(app.QMessageBox, "warning") as warning):
            self.window.change([a, app.transformed(b, t)])
            self.window.list.setCurrentRow(0)
            self.window.align()
            np.testing.assert_allclose(self.window.layers[1].points, b.points, atol=1e-3)
            self.assertIn("6 matching markers", self.window.message.text())
            warning.assert_not_called()
            self.window.change([a, app.replace(b, markers=markers[:3])])
            before = self.window.layers
            self.window.align()
            self.assertIs(self.window.layers, before)
            self.assertIn("Too few matching markers, not moved: b", warning.call_args.args[2])

    def test_box_around_highlighted(self):
        from PySide6.QtCore import QPointF, Qt
        from gitterknecht import app
        window = self.window
        a, b = self.layers
        self.assertEqual(list(window.boxes), [b])
        window.list.setCurrentRow(0)
        self.assertEqual(list(window.boxes), [a])
        lines = window.boxes[a].pos
        np.testing.assert_array_equal([lines.min(0), lines.max(0)], [a.points.min(0), a.points.max(0)])
        self.assertEqual(sum(isinstance(x, app.gl.GLLinePlotItem) for x in window.view.items), 2)  # with the axis cross

        window.view.dragged.emit(QPointF(400, 300), QPointF(450, 320), False)
        self.assertEqual(window.boxes[a].transform(), window.items[a].transform())
        self.assertFalse(window.boxes[a].transform().isIdentity())
        window.view.dropped.emit()
        self.assertEqual(list(window.boxes), window.layers[:1])

        window.point_action.setChecked(False)
        self.assertFalse(window.boxes)
        window.point_action.setChecked(True)
        window.list.item(0).setCheckState(Qt.CheckState.Unchecked)
        self.assertFalse(window.boxes)
        self.assertTrue(np.isfinite(app.box_lines(a.points[:1])).all())  # no size

    def test_delete_all_points(self):
        self.trim(self.layers[0], 3000)
        self.assertEqual((self.names(), self.names(visible=True)), (["a", "b"], ["b"]))

    def test_load_on_top(self):
        self.trim(self.layers[0], 10)
        with tempfile.TemporaryDirectory() as tmp:
            write_project(Path(tmp, "G", "P"), np.random.default_rng(0))
            self.window.load([Path(tmp, "G", "P")], 0.5, [])
        self.assertEqual(self.names(), ["a", "b", "G / P", "a edited"])
        self.assertEqual(self.window.list.currentRow(), 2)

    def test_arrows(self):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from gitterknecht import app

        def colored():
            image = layers.viewport().grab(app.QRect(0, 0, app.GUTTER - 2, layers.viewport().height())).toImage()
            pixels = (image.pixelColor(x, y) for x in range(image.width()) for y in range(image.height()))
            return sum(p.saturation() > 60 for p in pixels)

        layers = self.window.list
        layers.resize(300, 300)
        self.assertEqual(colored(), 0)
        self.trim(self.layers[0], 10)
        self.assertEqual([link[:2] for link in layers.links], [(0, 2)])
        self.assertGreater(colored(), 30)

        # the checkbox is drawn further to the right, and clicks must follow it
        rect = layers.visualItemRect(layers.item(1))
        for x in range(0, app.GUTTER, 4):
            QTest.mouseClick(layers.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(rect.left() + x, rect.center().y()))
        self.assertTrue(self.window.layers[1].visible)
        QTest.mouseClick(layers.viewport(), Qt.MouseButton.LeftButton,
                         pos=QPoint(rect.left() + app.GUTTER + 10, rect.center().y()))
        self.assertFalse(self.window.layers[1].visible)


class SaveTest(unittest.TestCase):
    def setUp(self):
        from gitterknecht import app

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)  # after closing the window, which holds the lock file open
        self.window = make_window(self)
        run_here(self.window)
        self.scan = Path(tmp.name, "Group_1", "Project_1")
        write_project(self.scan, np.random.default_rng(0))
        self.folder = Path(tmp.name, "Gehäuse")
        self.folder.mkdir()
        self.manifest = self.folder / app.MANIFEST
        self.warning = self.patch(app.QMessageBox, "warning")
        self.question = self.patch(app.QMessageBox, "question")
        self.choose = self.patch(app.QFileDialog, "getExistingDirectory", return_value=str(self.folder))
        self.window.load([self.scan], 1, [])

    def patch(self, *args, **values):
        patcher = mock.patch.object(*args, **values)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def trim(self, count):
        self.window.selection = {x: np.arange(len(x.points)) < count for x in self.window.clouds()}
        self.window.trim(False)

    def files(self):
        return {p.name for p in (self.folder / "checkpoints").iterdir()}

    def unlocked_window(self):
        """A second window that can open the same project, to compare them."""
        window = make_window(self)
        run_here(window)
        window._lock = mock.Mock()
        return window

    def reopened(self):
        window = self.unlocked_window()
        window.open_folder(self.folder)
        return window

    def assert_same(self, window):
        self.assertEqual(len(window.layers), len(self.window.layers))
        for a, b in zip(window.layers, self.window.layers):
            for name in ("name", "id", "parents", "visible", "editable", "voxel", "is_mesh"):
                self.assertEqual(getattr(a, name), getattr(b, name))
            np.testing.assert_array_equal(a.points, b.points)
            np.testing.assert_allclose(a.normals, b.normals, atol=1e-5)
            np.testing.assert_array_equal(a.color, b.color)
            np.testing.assert_array_equal(a.markers, b.markers)
            self.assertEqual(len(a.markers), 2)
            if a.is_mesh:
                np.testing.assert_array_equal(a.triangles, b.triangles)

    def test_project_from_before_the_rename(self):
        from gitterknecht import app

        self.window.save()
        old = self.manifest.rename(self.folder / app.OLD_MANIFEST)
        window = self.reopened()
        self.assert_same(window)
        window.save()
        self.assertTrue(self.manifest.exists())
        self.assertFalse(old.exists())
        self.assert_same(self.reopened())
        self.warning.assert_not_called()

    def test_round_trip(self):
        from gitterknecht import app

        window = self.window
        self.trim(10)
        ask = self.patch(app.MeshDialog, "exec", return_value=0)
        window.mesh()
        self.assertEqual(len(window.layers), 2)  # cancelled
        ask.return_value = 1
        window.mesh()
        window.smooth()
        window.simplify()
        self.assertLess(len(window.layers[-1].triangles), 0.6 * len(window.layers[-2].triangles))
        self.assertEqual([x.name for x in window.layers], ["Group_1 / Project_1", "Group_1 / Project_1 edited",
                                                          "Cleaned up", "Mesh", "Smoothed", "Simplified"])
        window.save()
        self.warning.assert_not_called()
        copy = self.folder / "scans" / "Group_1" / "Project_1"
        originals = [p.relative_to(self.scan) for p in self.scan.rglob("*") if p.is_file()]
        self.assertEqual(len(originals), 6)
        for name in originals:
            self.assertEqual((copy / name).read_bytes(), (self.scan / name).read_bytes())

        other = self.reopened()
        self.assert_same(other)
        self.assertEqual(other.layers[0].source, copy)
        before = self.files()
        other.save()  # nothing to copy or write
        self.warning.assert_not_called()
        self.assertEqual(self.files(), before)
        self.assertEqual([p.name for p in copy.parent.iterdir()], ["Project_1"])
        self.question.assert_not_called()

        data = json.loads(self.manifest.read_text(encoding="utf-8"))
        for entry in data["layers"]:
            entry["markers"] = [row[:7] for row in entry["markers"]]  # as saved before there were origins
        self.manifest.write_text(json.dumps(data), encoding="utf-8")
        for layer in self.reopened().layers:
            np.testing.assert_array_equal(layer.markers, layer.markers[:, [*range(7), 0, 1, 2]])
            self.assertEqual(len(layer.markers), 2)
        for entry in data["layers"]:
            del entry["markers"]  # as saved before there were any
        self.manifest.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual([x.markers.shape for x in self.reopened().layers], 6 * [(0, 10)])

    def test_save_again(self):
        window = self.window
        self.trim(10)
        window.save()
        first = self.files()
        self.trim(10)
        window.save()
        second = self.files()
        self.assertEqual((len(first), len(second), len(first & second)), (2, 2, 1))
        self.assert_same(self.reopened())
        window.undo()  # back to points whose file is gone
        window.save()
        self.assert_same(self.reopened())
        self.assertEqual(len(self.files()), 2)

        saved = self.reopened()
        self.trim(10)
        with mock.patch.object(process, "save_cloud", side_effect=OSError("disk full")):
            window.save()
        self.warning.assert_called_once()
        self.assertNotEqual(window.layers, window.clean)
        self.assertEqual(len(self.files()), 2)
        self.assertEqual([len(x.points) for x in self.reopened().layers], [len(x.points) for x in saved.layers])

    def test_save_without_source_folder(self):
        away = self.scan.rename(self.scan.with_name("away"))
        self.trim(10)
        self.window.save()
        self.warning.assert_called_once()
        self.assertIn(str(self.scan), self.warning.call_args.args[2])
        self.assertEqual(self.window.layers, self.window.clean)
        other = self.reopened()
        self.assert_same(other)
        self.assertEqual([x.source for x in other.layers], [None, None])

        away.rename(self.scan)  # e.g. the USB stick is back
        self.warning.reset_mock()
        self.window.save()
        self.warning.assert_not_called()
        self.assertEqual(self.reopened().layers[0].source, self.folder / "scans" / "Group_1" / "Project_1")

    def test_import_refuses_unsafe_names(self):
        from gitterknecht import app
        window = self.window
        window.folder = self.folder
        window.run_thread = lambda text, done, function: window._finish(done, function(), None)
        scanner = self.patch(usb, "Scanner", side_effect=lambda: FakeScanner({}))
        dialog = self.patch(app, "ImportDialog")
        for group, name in ("..", "Project_1"), ("Group_1", ".."), ("Group_1", "NUL"), ("", "Project_1"):
            dialog.return_value.chosen.return_value = [(group, name, DEVICE_DIR)]
            self.warning.reset_mock()
            scanner.reset_mock()
            window.import_scans()
            self.warning.assert_called_once()
            scanner.assert_called_once()  # only for the list
        self.assertFalse((self.folder / "scans").exists())

    def test_import(self):
        """Scans from the device go straight into the project, next to one of the same name."""
        from gitterknecht import app
        window = self.window
        window.save()
        window.run_thread = lambda text, done, function: window._finish(done, function(), None)
        files = {f"{DEVICE_DIR}/{p.relative_to(self.scan).as_posix()}": p.read_bytes()
                 for p in self.scan.rglob("*") if p.is_file()}
        self.patch(usb, "Scanner", side_effect=lambda: FakeScanner(files))
        dialog = self.patch(app, "ImportDialog")
        dialog.return_value.chosen.return_value = [("Group_1", "Project_1", DEVICE_DIR)]
        self.choose.reset_mock()
        window.import_scans()
        self.choose.assert_not_called()  # the project already has a folder
        copies = self.folder / "scans" / "Group_1"
        self.assertEqual(window.layers[1].source, copies / "Project_1 2")
        window.save()
        self.warning.assert_not_called()
        self.assertEqual({p.name for p in copies.iterdir()}, {"Project_1", "Project_1 2"})
        self.assert_same(self.reopened())

    def test_import_two_of_the_same_name(self):
        from gitterknecht import app
        window = self.window
        window.folder = self.folder
        window.run_thread = lambda text, done, function: window._finish(done, function(), None)
        files = {f"{DEVICE_DIR}/{p.relative_to(self.scan).as_posix()}": p.read_bytes()
                 for p in self.scan.rglob("*") if p.is_file()}
        self.patch(usb, "Scanner", side_effect=lambda: FakeScanner(files))
        self.patch(app, "ImportDialog").return_value.chosen.return_value = [("Group_1", "Project_1", DEVICE_DIR)] * 2
        window.import_scans()
        self.warning.assert_not_called()
        self.assertEqual([x.source.name for x in window.layers[1:]], ["Project_1", "Project_1 2"])

    def test_trim_on_import(self):
        from gitterknecht import app
        window = self.window
        window.folder = self.folder
        window.run_thread = lambda text, done, function: window._finish(done, function(), None)
        (self.scan / "frame0" / "TexFile_0.dat").write_bytes(b"photo")
        files = {f"{DEVICE_DIR}/{p.relative_to(self.scan).as_posix()}": p.read_bytes()
                 for p in self.scan.rglob("*") if p.is_file()}
        self.patch(usb, "Scanner", side_effect=lambda: FakeScanner(files))
        dialog = self.patch(app, "ImportDialog")
        dialog.return_value.chosen.return_value = [("Group_1", "Project_1", DEVICE_DIR)]
        self.assertTrue(window.trim_import.isChecked())
        window.trim_import.trigger()
        window.import_scans()
        window.trim_import.trigger()
        window.import_scans()
        self.warning.assert_not_called()
        full, trimmed = (window.folder / "scans" / "Group_1" / name / "frame0" for name in ("Project_1", "Project_1 2"))
        self.assertEqual({p.name for p in full.iterdir()} - {p.name for p in trimmed.iterdir()}, {"TexFile_0.dat"})
        sizes = [(p / "WeightFile_0.dat").stat().st_size for p in (full, trimmed)]
        self.assertEqual(sizes[0] - sizes[1], 5)  # the deleted points
        np.testing.assert_array_equal(window.layers[1].points, window.layers[2].points)

    def importing_window(self):
        """A window with an empty project that is about to import `self.folder`, saved with an edited layer."""
        self.trim(10)
        self.window.save()
        window = self.unlocked_window()
        window.run_thread = lambda text, done, function: window._finish(done, function(), None)
        window.folder = self.folder.with_name("other")
        window.folder.mkdir()
        return window

    def test_import_saved_project(self):
        window = self.importing_window()
        window.import_project()
        window.import_project()  # again, so that all names and ids are taken
        self.warning.assert_not_called()
        name = "Group_1 / Project_1"
        self.assertEqual([x.name for x in window.layers], [name, f"{name} 2", f"{name} edited", f"{name} edited 2"])
        raw, raw2, edited, edited2 = window.layers
        self.assertEqual((edited.parents, edited2.parents), ((raw.id,), (raw2.id,)))
        self.assertEqual(len({x.id for x in window.layers + self.window.layers}), 6)
        copies = window.folder / "scans" / "Group_1"
        self.assertEqual((raw.source, raw2.source), (copies / "Project_1", copies / "Project_1 2"))
        self.assertTrue((raw2.source / "scan.proj").exists())
        np.testing.assert_array_equal(edited2.points, self.window.layers[1].points)
        window.save()
        other = self.unlocked_window()
        other.open_folder(window.folder)
        self.assertEqual([(x.name, x.id, x.parents, x.source) for x in other.layers],
                         [(x.name, x.id, x.parents, x.source) for x in window.layers])
        window.undo()
        self.assertEqual(window.layers, [raw, edited])

    def test_scan_list(self):
        from gitterknecht import app
        window = self.window

        def listed():
            tops = [window.scan_tree.topLevelItem(i) for i in range(window.scan_tree.topLevelItemCount())]
            return [(top.text(0), top.text(1), [(top.child(i).text(0), top.child(i).text(1))
                                                for i in range(top.childCount())]) for top in tops]

        (self.scan / "frame0" / "TexFile_0.dat").write_bytes(bytes(3_000_000))
        self.assertEqual(listed(), [])  # loaded from elsewhere, not in the project yet
        window.save()
        one = ("Group_1", "3 MB", [("Project_1", "3 MB")])
        self.assertEqual(listed(), [one])

        write_project(self.scan.with_name("Project_2"), np.random.default_rng(1))
        (self.scan.with_name("Project_2") / "photo").write_bytes(bytes(5_000_000))
        other = self.scan.parent.with_name("Group_2") / "Project_1"
        write_project(other, np.random.default_rng(2))
        window.load([self.scan.with_name("Project_2"), other], 1, [])
        window.scan_tree.topLevelItem(0).setExpanded(False)
        self.assertEqual(listed(), [one])
        self.assertFalse(window.scan_tree.topLevelItem(0).isExpanded())  # nothing new, so it stays as it was
        window.save()
        both = [("Group_1", "8 MB", [("Project_1", "3 MB"), ("Project_2", "5 MB")]),
                ("Group_2", "0 MB", [("Project_1", "0 MB")])]
        self.assertEqual(listed(), both)

        self.question.return_value = app.QMessageBox.StandardButton.Yes
        window.close_project()
        self.assertEqual(listed(), [])
        window.open_folder(self.folder)
        self.assertEqual(listed(), both)
        self.warning.assert_not_called()

    def test_layer_size_on_disk(self):
        from gitterknecht import app

        def size():
            return self.window.layer_total.text().split(" / ")[1]

        self.window.save()
        self.assertEqual(size(), "Size on disk: 0 MB")
        (self.folder / "checkpoints" / "large").write_bytes(bytes(2_000_000))
        self.window.save()  # without anything to write
        self.assertEqual(size(), "Size on disk: 2 MB")
        self.question.return_value = app.QMessageBox.StandardButton.Yes
        self.window.close_project()
        self.assertEqual(size(), "Size on disk: 0 MB")
        self.window.open_folder(self.folder)
        self.assertEqual(size(), "Size on disk: 2 MB")

    def test_rename_scans(self):
        from gitterknecht import app
        window = self.window
        ask = self.patch(app.QInputDialog, "getText")

        def rename(path, name):
            ask.return_value = name, True
            window._rename_scan(path)

        window.save()
        self.trim(10)
        window.save()
        layers, scans = window.layers, self.folder / "scans"
        saved = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.trim(10)  # not saved, and must not be by renaming
        unsaved = window.layers
        rename(scans / "Group_1", " Gehäuse ")
        rename(scans / "Gehäuse" / "Project_1", "oben")
        rename(scans / "Gehäuse" / "oben", "Oben")  # the same folder on Windows
        self.warning.assert_not_called()
        scan = scans / "Gehäuse" / "Oben"
        self.assertEqual([p.name for p in scans.iterdir()], ["Gehäuse"])
        self.assertEqual([p.name for p in scan.parent.iterdir()], ["Oben"])
        top = window.scan_tree.topLevelItem(0)
        self.assertEqual((top.text(0), top.child(0).text(0)), ("Gehäuse", "Oben"))
        saved["layers"][0]["source"] = "scans/Gehäuse/Oben"
        self.assertEqual(json.loads(self.manifest.read_text(encoding="utf-8")), saved)
        self.assertEqual((window.layers, window.clean), (unsaved, layers))
        window.undo()
        window.undo()
        window.save()  # does not copy the scan again
        self.assertEqual([p.name for p in scans.iterdir()], ["Gehäuse"])
        other = self.reopened()
        self.assertEqual(other.layers[0].source, scan)
        other._keep_lock(None)

        other = scan.with_name("unten")
        write_project(other, np.random.default_rng(1))
        for name in "unten", "", "..", "a/b", "a\\b", "C:b", "a*", "a.", "NUL", "a.part":
            self.warning.reset_mock()
            rename(scan, name)
            self.warning.assert_called_once()
        self.warning.reset_mock()
        before = self.manifest.read_bytes()
        with mock.patch.object(app.Path, "replace", side_effect=OSError("disk full")):
            rename(scan, "neu")
        self.warning.assert_called_once()
        self.assertEqual({p.name for p in scan.parent.iterdir()}, {"Oben", "unten"})
        self.assertEqual(self.manifest.read_bytes(), before)
        ask.return_value = "neu", False
        window._rename_scan(scan)
        self.assertTrue(scan.exists())

    def test_rename_scan_before_saving(self):
        from gitterknecht import app
        window = self.window
        window.folder = self.folder
        window._copy_scan(self.scan, lambda copy: window.load([copy], 1, []))
        window._show_scans()
        scans = self.folder / "scans"
        self.patch(app.QInputDialog, "getText", return_value=("Teil", True))
        window._rename_scan(scans / "Group_1")
        self.warning.assert_not_called()
        self.assertFalse(self.manifest.exists())
        window.save()
        self.warning.assert_not_called()
        self.assertEqual([x.source for x in self.reopened().layers],  # the first is from outside, copied only now
                         [scans / "Group_1" / "Project_1", scans / "Teil" / "Project_1"])

    def scan_menu(self, *items):
        """The context menu of raw scans as {text: function}, after highlighting these items."""
        from gitterknecht import app
        tree = self.window.scan_tree
        tree.clearSelection()
        for item in items:
            item.setSelected(bool(item.flags() & app.Qt.ItemFlag.ItemIsSelectable))  # as a click does
        with mock.patch.object(app, "QMenu") as menu, mock.patch.object(tree, "itemAt", return_value=items[0] if items else None):
            self.window._scan_menu(app.QPoint())
        return dict(call.args for call in menu.return_value.addAction.call_args_list)

    def test_import_listed_scan_again(self):
        from gitterknecht import app
        window = self.window
        window.save()
        window.run_thread = lambda text, done, function: window._finish(done, function(), None)
        self.patch(app.QInputDialog, "exec", return_value=1)
        self.patch(app.QInputDialog, "doubleValue", return_value=3.0)
        group = window.scan_tree.topLevelItem(0)
        for items in [group.child(0)], [group, group.child(0)]:  # the second time, still only one scan
            self.scan_menu(*items)["Import selected…"]()
        window.save()
        self.warning.assert_not_called()
        name, scan = "Group_1 / Project_1", self.folder / "scans" / "Group_1" / "Project_1"
        layers = self.reopened().layers
        self.assertEqual([(x.name, x.voxel, x.source) for x in layers],
                         [(name, 1, scan), (f"{name} 2", 3, scan), (f"{name} 3", 3, scan)])
        self.assertLess(len(layers[1].points), len(layers[0].points))
        self.assertEqual([p.name for p in scan.parent.iterdir()], ["Project_1"])  # not copied again

    def test_scan_menu(self):
        from gitterknecht import app
        window = self.window
        window.save()
        write_project(self.folder / "scans" / "Project_9", np.random.default_rng(1))  # without a group
        window._show_scans()
        tops = {window.scan_tree.topLevelItem(i).text(0): window.scan_tree.topLevelItem(i) for i in range(2)}

        def offered(*items):
            return list(self.scan_menu(*items))

        self.assertEqual(offered(), [])
        self.assertEqual(offered(tops["scans"]), [])  # not the folder that holds all scans
        for item in tops["scans"].child(0), tops["Group_1"], tops["Group_1"].child(0):
            self.assertEqual(offered(item), ["Import selected…", "Rename…", "Delete selected (Del)"])
        self.assertEqual(offered(tops["scans"].child(0), tops["Group_1"]), ["Import selected…", "Delete selected (Del)"])
        window.busy = True
        self.assertEqual(offered(tops["Group_1"]), [])
        window.busy = False
        shutil.rmtree(self.folder / "scans" / "Group_1")  # in another program
        self.assertEqual(offered(tops["Group_1"]), [])
        self.assertEqual(window.scan_tree.topLevelItemCount(), 1)

    def test_import_several_listed_scans(self):
        from gitterknecht import app
        window, scans = self.window, self.folder / "scans"
        window.save()
        for name in "Group_1/Project_2", "Group_2/Project_1", "Group_2/Project_2":
            write_project(scans / name, np.random.default_rng(1))
        window._show_scans()
        window.run_thread = lambda text, done, function: window._finish(done, function(), None)
        ask = self.patch(app.QInputDialog, "exec", return_value=1)
        one, two = (window.scan_tree.topLevelItem(i) for i in range(2))
        self.scan_menu(two, one.child(1))["Import selected…"]()
        ask.assert_called_once()
        self.assertEqual([x.source for x in window.layers[1:]],
                         [scans / "Group_1" / "Project_2", scans / "Group_2" / "Project_1", scans / "Group_2" / "Project_2"])

    def test_delete_scans(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from gitterknecht import app
        window, scans = self.window, self.folder / "scans"
        window.save()
        for name in "Group_1/Project_2", "Group_2/Project_1", "Group_2/Project_2":
            write_project(scans / name, np.random.default_rng(1))
            (scans / name / "photo").write_bytes(bytes(5_000_000 if name == "Group_2/Project_2" else 1_000_000))
        window._show_scans()
        self.assertEqual(window.scan_total.text(), "Size on disk: 7 MB")
        layers = window.layers
        self.trim(10)

        def left():
            return [p.relative_to(scans).as_posix() for p in scans.glob("*/*")]

        one, two = (window.scan_tree.topLevelItem(i) for i in range(2))
        everything = left()
        self.question.return_value = app.QMessageBox.StandardButton.No
        self.scan_menu(one.child(0), two)["Delete selected (Del)"]()
        self.assertEqual(left(), everything)
        self.question.return_value = app.QMessageBox.StandardButton.Yes
        window.busy = True
        window._delete_scans()
        window.busy = False
        self.assertEqual(left(), everything)
        with mock.patch.object(app.Path, "rename", side_effect=PermissionError("in use")):
            window._delete_scans()
        self.warning.assert_called_once()
        self.assertEqual(left(), everything)
        self.warning.reset_mock()

        QTest.keyClick(window.scan_tree, Qt.Key.Key_Delete)
        self.assertIn("3 raw scan(s) (6 MB)", self.question.call_args.args[2])
        self.assertEqual(left(), ["Group_1/Project_2"])
        self.assertEqual([p.name for p in scans.iterdir()], ["Group_1"])  # the empty group is gone
        self.assertEqual(window.scan_total.text(), "Size on disk: 1 MB")
        window.undo()
        self.assertEqual(window.layers, layers)
        window.save()  # does not copy the deleted scan again
        self.assertEqual(left(), ["Group_1/Project_2"])
        self.assert_same(self.reopened())
        window.load([self.scan], 1, [])
        window.save()  # but does if it was opened again
        self.assertEqual(sorted(left()), ["Group_1/Project_1", "Group_1/Project_2"])
        self.warning.assert_not_called()

    def test_import_starts_next_to_last_import(self):
        from gitterknecht import app
        window = self.importing_window()
        projects_dir = window.projects_dir
        self.choose.return_value = str(self.scan)
        ask = self.patch(app.QInputDialog, "exec", return_value=0)
        window.import_project()  # cancelled
        self.assertEqual(window.import_dir, Path.home())
        ask.return_value = 1
        for folder in self.scan, self.folder:  # a scan, a saved project
            self.choose.return_value = str(folder)
            window.import_project()
            other = make_window(self)  # after a restart
            self.assertEqual((other.import_dir, other.projects_dir, other.export_dir),
                             (folder.parent, projects_dir, Path.home()))
            self.choose.return_value = ""
            for w in window, other:
                w.import_project()
                self.assertEqual(self.choose.call_args.args[2], str(folder.parent))
        self.warning.assert_not_called()

    def test_import_project_without_scans(self):
        window = self.importing_window()
        shutil.rmtree(self.folder / "scans")
        window.import_project()
        self.assertEqual([x.source for x in window.layers], [None, None])
        window.save()
        self.warning.assert_not_called()

    def test_import_refuses_foreign_scans(self):
        window = self.importing_window()
        data = json.loads(self.manifest.read_text("utf-8"))
        for source in ("../Group_1/Project_1", str(self.scan)):
            data["layers"][0]["source"] = source
            self.manifest.write_text(json.dumps(data), "utf-8")
            self.warning.reset_mock()
            window.import_project()
            self.warning.assert_called_once()
            self.assertEqual((window.layers, list(window.folder.iterdir())), ([], []))

    def test_import_exscan_project(self):
        from gitterknecht import app
        window = self.importing_window()
        write_project(self.scan.with_name("Project_2"), np.random.default_rng(1))
        self.choose.return_value = str(self.scan.parent)
        ask = self.patch(app.QInputDialog, "exec", return_value=0)
        window.import_project()
        self.assertEqual((window.layers, list(window.folder.iterdir())), ([], []))
        ask.return_value = 1
        copies = window.folder / "scans" / "Group_1"
        copy_scan = process.copy_scan

        def fail_second(source, target):
            if source.name == "Project_2":
                raise OSError("disk full")
            copy_scan(source, target)

        with mock.patch.object(process, "copy_scan", fail_second):
            window.import_project()
        self.warning.assert_called_once()
        self.assertEqual((window.layers, list(copies.iterdir())), ([], []))
        window.import_project()
        self.assertEqual([x.source for x in window.layers], [copies / "Project_1", copies / "Project_2"])
        self.assertTrue((copies / "Project_2" / "scan.proj").exists())

        window.clean = window.layers  # do not ask about unsaved changes
        window.close_project()
        self.choose.side_effect = [str(self.scan), ""]  # no folder for the project, so nowhere to copy to
        window.import_project()
        self.assertEqual((window.layers, window.folder), ([], None))

    def test_copy_scan_into_itself(self):
        with self.assertRaises(OSError):
            process.copy_scan(self.scan, self.scan / "new" / "scans" / "Project_1")
        self.assertFalse((self.scan / "new").exists())

    def test_cancel_import(self):
        from gitterknecht import app
        window = self.window
        window.folder = self.folder

        def run_thread(text, done, function):
            window.cancelled = text == "Copying…"
            try:
                result, error = function(), None
            except usb.ScannerError as e:
                result, error = None, e
            window._finish(done, result, error)

        window.run_thread = run_thread
        self.patch(usb, "Scanner", side_effect=lambda: FakeScanner({DEVICE_DIR + "/scan.proj": b"abc"}))
        self.patch(app, "ImportDialog").return_value.chosen.return_value = [("Group_1", "Project_1", DEVICE_DIR)]
        window.import_scans()
        self.warning.assert_not_called()
        self.assertEqual(window.message.text(), "Cancelled.")
        self.assertEqual(list((self.folder / "scans" / "Group_1").iterdir()), [])
        self.assertEqual(len(window.layers), 1)

    def test_choose_folder(self):
        self.choose.side_effect = [str(self.scan.parent), ""]  # has files, cancelled
        self.window.save()
        self.warning.assert_called_once()
        self.assertIsNone(self.window.folder)
        (self.scan / "new").mkdir()
        self.choose.side_effect = [str(self.scan / "new"), str(self.folder)]
        self.window.save()
        self.assertEqual(self.window.folder, self.folder)

    def test_dialogs_start_next_to_project(self):
        self.window.save()
        self.assertEqual(self.choose.call_args.args[2], str(Path.home()))  # no project opened yet
        window = self.reopened()
        other = make_window(self)  # after a restart
        self.assertEqual((other.export_dir, other.projects_dir), (Path.home(), self.folder.parent))
        self.choose.return_value = ""  # cancelled
        for action in window.open, window.new_project, window.open:  # the last without a project
            self.choose.reset_mock()
            action()
            self.assertEqual(self.choose.call_args.args[2], str(self.folder.parent))
        self.assertIsNone(window.folder)

    def test_refuses_foreign_files(self):
        self.window.save()
        data = json.loads(self.manifest.read_text("utf-8"))
        for file in ("../x.ply", "..", "C:x.ply", "a\\x.ply", 5):
            data["layers"][0]["file"] = file
            self.manifest.write_text(json.dumps(data), "utf-8")
            self.warning.reset_mock()
            self.assertEqual(self.reopened().layers, [])
            self.warning.assert_called_once()

    def test_damaged_checkpoint(self):
        self.window.save()
        for p in (self.folder / "checkpoints").iterdir():
            p.write_bytes(b"")
        self.assertEqual(self.reopened().layers, [])
        self.warning.assert_called_once()

    def last_actions(self, window):
        window._fill_last_menu()
        *actions, separator, clear = window.last_menu.actions()
        self.assertEqual((separator.isSeparator(), clear.text()), (True, "Clear list"))
        self.assertEqual(window.last_menu.isEnabled(), bool(actions))
        return actions

    def test_last_projects(self):
        from gitterknecht import app
        window = self.window
        self.assertEqual(self.last_actions(window), [])
        self.assertFalse(self.last.exists())  # nothing is written before there is a project
        window.save()
        other = self.unlocked_window()
        action, = self.last_actions(other)
        self.assertEqual(action.text(), str(self.folder))
        action.trigger()
        self.assert_same(other)

        for i in range(12):
            other._remember(self.folder.with_name(f"a, b & {i}"))
        other._remember(self.folder)
        self.assertEqual(app.last_projects(), [self.folder, *(self.folder.with_name(f"a, b & {i}")
                                                              for i in range(11, 2, -1))])
        missing = self.last_actions(other)[1]
        self.assertTrue(missing.text().endswith("a, b && 11"))
        self.question.return_value = app.QMessageBox.StandardButton.No
        missing.trigger()
        self.assertEqual(len(app.last_projects()), 10)
        self.question.return_value = app.QMessageBox.StandardButton.Yes
        missing.trigger()
        self.assertEqual(len(app.last_projects()), 9)
        self.last_actions(other)
        other.last_menu.actions()[-1].trigger()
        self.assertEqual((app.last_projects(), self.last_actions(other)), ([], []))
        self.assert_same(other)  # still open
        self.warning.assert_not_called()

    def test_last_projects_errors(self):
        from gitterknecht import app
        self.last.write_bytes(b"\x00\xff\xfe junk")
        self.assertEqual(self.last_actions(self.window), [])
        self.assertEqual(app.last_dir("projects_dir"), Path.home())
        self.window.save()
        self.assertEqual(app.last_projects(), [self.folder])
        self.patch(app, "LAST_PROJECTS", self.manifest / "last.ini")  # not a folder, so it cannot be written
        self.window.save()
        self.assertRegex(self.window.message.text(), "^Saved .* Could not update the last folders")
        self.warning.assert_not_called()

    def test_asks_before_discarding(self):
        from gitterknecht import app
        self.window.save()
        self.trim(10)
        self.question.return_value = app.QMessageBox.StandardButton.No
        self.window.open_folder(self.folder)
        self.assertEqual(len(self.window.layers), 2)
        self.assertFalse(self.window.close())
        self.question.return_value = app.QMessageBox.StandardButton.Yes
        self.window.open_folder(self.folder)
        self.assertEqual(len(self.window.layers), 1)

    def test_close_project(self):
        from gitterknecht import app
        window = self.window
        window.save()
        self.trim(10)
        before = self.files()
        self.question.return_value = app.QMessageBox.StandardButton.No
        window.close_project()
        self.assertEqual((len(window.layers), window.folder), (2, self.folder))
        self.question.return_value = app.QMessageBox.StandardButton.Yes
        window.close_project()
        window.undo()  # must not bring the closed project back
        self.assertEqual((window.layers, window.folder, window.list.count()), ([], None, 0))
        self.assertEqual(self.files(), before)
        self.question.reset_mock()
        self.assertTrue(window._discard())
        self.question.assert_not_called()
        window.open_folder(self.folder)
        self.assertEqual(len(window.layers), 1)

    def test_new_project(self):
        from gitterknecht import app
        window = self.window
        window.save()
        self.trim(10)
        self.choose.reset_mock()
        self.question.return_value = app.QMessageBox.StandardButton.No
        window.new_project()
        self.choose.assert_not_called()
        self.assertEqual((len(window.layers), window.folder), (2, self.folder))
        self.question.return_value = app.QMessageBox.StandardButton.Yes
        new = self.folder.with_name("new")
        new.mkdir()
        self.choose.side_effect = [str(new)]
        window.new_project()
        self.assertEqual((window.layers, window.folder), ([], new))
        self.assertFalse((self.folder / app.LOCK).exists())
        self.assertTrue((new / app.LOCK).exists())
        self.choose.side_effect = [""]  # cancelled
        window.new_project()
        self.assertEqual((window.layers, window.folder), ([], None))
        self.assertFalse((new / app.LOCK).exists())

    def test_lock(self):
        from gitterknecht import app
        window, lock = self.window, self.folder / app.LOCK
        window.save()
        window.open_folder(self.folder)  # its own lock is no obstacle
        self.warning.assert_not_called()
        self.assertTrue(lock.exists())

        other = make_window(self)
        run_here(other)
        other.open_folder(self.folder)
        self.warning.assert_called_once()
        self.assertEqual((other.layers, other.folder), ([], None))
        window.close_project()
        self.assertFalse(lock.exists())
        other.open_folder(self.folder)
        self.assertEqual(len(other.layers), 1)
        self.assertTrue(other.close())
        self.assertFalse(lock.exists())

        for p in (self.folder / "checkpoints").iterdir():
            p.write_bytes(b"")
        window.open_folder(self.folder)  # fails while loading
        self.assertFalse(lock.exists())
        self.manifest.write_text("{}", "utf-8")
        window.open_folder(self.folder)  # fails before that
        self.assertFalse(lock.exists())
        self.question.assert_not_called()

    def test_lock_left_behind(self):
        from gitterknecht import app
        window, lock = self.window, self.folder / app.LOCK
        window.save()
        window.close_project()
        subprocess.run([sys.executable, "-c", "import os, sys; from PySide6.QtCore import QLockFile; "
                        "lock = QLockFile(sys.argv[1]); lock.tryLock(0); os._exit(0)", str(lock)], check=True)
        crashed = lock.read_text("utf-8").split("\n")
        window.open_folder(self.folder)
        self.assertEqual(len(window.layers), 1)
        self.question.assert_not_called()
        window.close_project()

        crashed[2:4] = "OTHER-PC", "0" * 36  # name and id of the computer
        lock.write_text("\n".join(crashed), "utf-8")
        self.question.return_value = app.QMessageBox.StandardButton.No
        window.open_folder(self.folder)
        self.assertIn("OTHER-PC", self.question.call_args.args[2])
        self.assertEqual((window.layers, lock.read_text("utf-8")), ([], "\n".join(crashed)))
        self.question.return_value = app.QMessageBox.StandardButton.Yes
        window.open_folder(self.folder)
        self.assertEqual(len(window.layers), 1)
        self.assertNotIn("OTHER-PC", lock.read_text("utf-8"))
        self.warning.assert_not_called()


class FakeScanner(usb.Scanner):
    """Answers like the device, one message per USB transfer. The last request is answered first."""

    def __init__(self, files):
        self.files, self.count, self.replies = files, 0, []
        self.hid, self.out, self.in_, self.pinged = self, self, self, False
        self.hid_in, self.reports = mock.Mock(read=lambda size, timeout: self.reports.pop(0)), []
        self.connected, self.refuse = [], False  # the connection commands received
        self.wMaxPacketSize = 1024
        self.corrupt = False
        self.lose = 0  # number of download replies that never arrive

    def close(self):
        pass

    def queue(self, kind, body):
        message = bytearray(usb.encode_message(kind, body, 1))
        if (4 + len(message)) % 512 == 0:  # the device avoids transfers of this length
            message[1] = 2
            message += b"0"
        self.replies.insert(0, struct.pack(">I", len(message)) + message)

    def write(self, data, timeout):
        if len(data) == 1023:
            if data[5] == usb.COMMAND:
                command = cbor2.loads(data[10:])
                self.connected.append(command["messageId"])
                answer = command | {"deviceSerialNumber": "S1", "error": int(self.refuse), "result": not self.refuse}
                self.reports += [usb.encode_report(usb.COMMAND, usb._bytes(cbor2.dumps(x)))
                                 for x in (command | {"messageId": 16385}, answer)]  # first a status message
            elif data[5] == usb.GOODBYE:
                self.connected.append("goodbye")
            else:
                self.pinged = data[:10] == bytes.fromhex("00000034 0103 0000002e")
            return
        if not self.pinged:
            return  # like the device
        kind, body = data[13], data[18:]
        self.queue(usb.DATA, b"\xa1unrelated")  # the device also sends messages nobody asked for
        if kind == usb.REQUEST:
            request = cbor2.loads(body)
            result = {"projectsInfo": {"Group_1": []},
                      "deviceInfo": {"batteryValue": 0.91, "devStorageState": "974.9/991.1"}}[request["funcName"]]
            self.queue(usb.REPLY, cbor2.dumps({"id": request["id"], "ErrorCode": 0, "result": result}))
            return
        if not self.connected:
            return  # like the device after a restart
        r = usb._Reader(body)
        op, payload, checksum, tag = r.unpack("B"), r.bytes(), r.bytes(), bytes(r.bytes())
        assert checksum == usb._checksum(op, payload, None if op == usb.LIST_DIR else tag, 0)
        p = usb._Reader(payload)
        path = p.string()
        if op == usb.LIST_DIR:
            entries = [(path + "/frame0", 4096, False)] + [(n, len(b), True) for n, b in self.files.items()]
            reply = struct.pack(">I", len(entries)) + b"".join(
                usb._string(n) + struct.pack(">Q?", size, is_file) for n, size, is_file in entries)
        elif self.lose:
            self.lose -= 1
            return
        else:
            start, end = p.unpack("Q"), p.unpack("Q")
            session = tag.decode().split("|")[0]
            reply = usb._string(session) + struct.pack(">QQ", 0, start) + usb._bytes(self.files[path][start:end + 1])
        checksum = usb._checksum(op, reply, tag, 0)
        self.queue(usb.DATA, usb.encode_operation(op, reply, tag, b"1" if self.corrupt else checksum))

    def read(self, size, timeout):
        if not self.replies:
            raise usb.usb.core.USBTimeoutError("Operation timed out")
        data = self.replies[0]
        self.replies[0] = data[size:]
        if len(data) < size:
            self.replies.pop(0)
        return data[:size]


class UsbTest(unittest.TestCase):
    def test_message_sizes(self):
        """Sizes observed with a real scanner."""
        preview = DEVICE_DIR + "/preview.png"
        request = cbor2.dumps({"funcName": "deviceInfo", "id": 1, "params": {"QString": "Hello"}})
        self.assertEqual(len(usb.encode_message(usb.REQUEST, request, 2)), 65)

        def without_checksum(message):  # its length varies with its value
            r = usb._Reader(message)
            r.unpack("B"), r.bytes()
            return len(usb.encode_message(usb.DATA, message, 4)) - len(r.bytes())

        self.assertEqual(without_checksum(usb.encode_list_dir(preview, 0)) + 10, 244)
        tag = f"23c37b07-d209-4527-b470-219b4d9491fe|{preview}|0|29482".encode()
        self.assertEqual(without_checksum(usb.encode_download(preview, 0, 29482, tag)) + 10, 392)

    def test_download(self):
        files = {DEVICE_DIR + "/scan.proj": b"abc", DEVICE_DIR + "/frame0/empty.dat": b"",
                 DEVICE_DIR + "/frame0/FrameCloud_0.dat": np.arange(2560000, dtype="<u4").tobytes()}
        self.enterContext(mock.patch.object(usb, "BLOCK", 1000000))  # more parts than requests at a time
        scanner = FakeScanner(files)
        self.assertEqual(scanner.projects(), {"Group_1": []})
        with tempfile.TemporaryDirectory() as tmp:
            steps = []
            scanner.download(DEVICE_DIR, Path(tmp, "P"), lambda done, total: steps.append((done, total)))
            for name, data in files.items():
                self.assertEqual(Path(tmp, "P", name[len(DEVICE_DIR) + 1:]).read_bytes(), data)
            self.assertEqual(steps[-1], (10240003, 10240003))
            with self.assertRaises(usb.ScannerError):  # never overwrites
                scanner.download(DEVICE_DIR, Path(tmp, "P"))
            scanner.corrupt = True
            with self.assertRaises(usb.ScannerError):
                scanner.download(DEVICE_DIR, Path(tmp, "Q"))
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["P"])

    def test_connect(self):
        scanner = FakeScanner({DEVICE_DIR + "/a.dat": b"abc"})
        with self.assertRaises(usb.NoAnswer):
            scanner.list_dir(DEVICE_DIR)
        with tempfile.TemporaryDirectory() as tmp:
            scanner.download(DEVICE_DIR, Path(tmp, "P"))
            self.assertEqual(scanner.connected, [usb.CONNECT, usb.DISCONNECT, "goodbye"])
            scanner.refuse = True
            with self.assertRaisesRegex(usb.ScannerError, "refused"):
                scanner.download(DEVICE_DIR, Path(tmp, "Q"))

    def test_lost_reply(self):
        data = np.arange(1000, dtype="<u4").tobytes()
        scanner = FakeScanner({DEVICE_DIR + "/a.dat": data})
        self.enterContext(mock.patch.object(usb, "BLOCK", 500))
        with tempfile.TemporaryDirectory() as tmp:
            scanner.lose = 1
            scanner.download(DEVICE_DIR, Path(tmp, "P"))
            self.assertEqual(Path(tmp, "P", "a.dat").read_bytes(), data)
            scanner.lose = 1000
            with self.assertRaisesRegex(usb.ScannerError, "did not answer"):
                scanner.download(DEVICE_DIR, Path(tmp, "Q"))
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["P"])

    def test_checksum(self):
        self.assertEqual(usb._checksum(0x38, None, None, 0), b"3799784069")  # sent by the scanner
        self.assertEqual(usb._crc(bytes(range(251)) * 5), 711622173)

    def test_ping_needed(self):
        with mock.patch.object(usb, "encode_ping", return_value=bytes(1023)):
            with self.assertRaisesRegex(usb.ScannerError, "did not answer"):
                FakeScanner({}).projects()

    def test_padded_message(self):
        scanner = FakeScanner({})
        for size in (1024, usb.READ):
            body = bytes(size - 22)
            scanner.queue(usb.DATA, body)
            self.assertEqual(len(scanner.replies[0]), size + 1)
            self.assertEqual(bytes(scanner._read_message()[6:]), body)
            self.assertEqual(scanner.replies, [])

    def test_unknown_message_format(self):
        scanner = FakeScanner({})
        scanner.queue(usb.DATA, b"abc")
        scanner.replies[0] = scanner.replies[0][:7] + b"\2" + scanner.replies[0][8:]
        with self.assertRaisesRegex(usb.ScannerError, "Unknown message format"):
            scanner._read_message()

    def test_unsafe_paths(self):
        for name in ("/a/b/../../x", "/a/b/c:\\x", "/a/b"):
            with self.assertRaises(usb.ScannerError):
                usb.local_path("/a/b", name, "out")


if __name__ == "__main__":
    unittest.main()
