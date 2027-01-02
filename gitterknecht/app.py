"""The main window."""
import ctypes
import html
import json
import math
import ntpath
import re
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import suppress
from dataclasses import dataclass, field, replace
from itertools import groupby, product
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyqtgraph.opengl as gl
from OpenGL import GL
from PySide6.QtCore import (
    QEvent, QEventLoop, QItemSelectionModel, QLineF, QLockFile, QPoint, QPointF, QRect, QSettings, QSize, QStandardPaths,
    QSysInfo, Qt, QTimer, Signal)
from PySide6.QtGui import (
    QAction, QActionGroup, QColor, QCursor, QIcon, QImage, QKeySequence, QMatrix4x4, QMouseEvent, QPainter, QPainterPath,
    QPen, QRegion, QShortcut, QVector3D)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDockWidget, QDoubleSpinBox, QFileDialog, QFormLayout,
    QFrame, QGridLayout, QHeaderView, QInputDialog, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QRubberBand, QStyledItemDelegate, QToolButton, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget)
from pyqtgraph.opengl.items import GLScatterPlotItem as scatter

from . import __version__, estimate, process, project

COLORS = np.array([[0.45, 0.7, 1], [1, 0.75, 0.35], [0.5, 0.9, 0.5], [0.95, 0.55, 0.85], [0.6, 0.9, 0.9]], np.float32)
COLOR_NAMES = "blue", "orange", "green", "pink", "cyan"  # of COLORS
MIN_OVERLAP = 0.3
MIN_MARKERS = 4  # that match; fewer often do by chance
SAMPLE = 500_000  # points to read for an estimate, all scans together
MANIFEST = "gitterknecht_prj.json"  # marks a saved project folder
OLD_MANIFEST = "ssurfacer_prj.json"  # its name before the program was renamed
LOCK = "gitterknecht_prj.lock"  # exists while the project is open
# The only file written outside of project folders; on Windows in %LOCALAPPDATA%
LAST_PROJECTS = Path(QStandardPaths.writableLocation(
    QStandardPaths.StandardLocation.GenericConfigLocation)) / "gitterknecht.ini"
APP_ICON = Path(__file__).with_name("assets") / "app-icons/gitterknecht.ico"  # rendered from the svg files next to it
TOOL_ICONS = Path(__file__).with_name("assets") / "tool-icons"
ISLAND_GAP = 6  # pixels between the parts of the toolbar
GUTTER = 36  # pixels left of the layer list for the arrows
SNAP = 20  # pixels from the mouse to a point that the sphere select snaps to, or whose layer a click highlights
SELECTED = 1.0, 0.15, 0.1  # red
DOT = 1.5  # diameter of the drawn points relative to their distance from each other; 2 closes all gaps, but blurs the points together
BAND = 40  # pixels; depth colors repeat after the depth that is this long on the screen

# Depth colors are computed on the graphics card, as they change with every camera movement. They keep the brightness
# of the shading and leave out red. Dots grow when the camera comes closer, so that a surface does not dissolve into
# points; pyqtgraph's pxMode=False does that too, but without a smallest size and wrong in the orthographic view.
# pyqtgraph has no way to pass a shader for points, so this extends its own.
for _shader in scatter.SHADER_CORE, scatter.SHADER_LEGACY:
    _shader[GL.GL_VERTEX_SHADER] = _shader[GL.GL_VERTEX_SHADER].replace("void main() {", """
        uniform vec2 u_bands;  // distance of the view's center, depth of a period or 0 for normal colors
        uniform float u_dot;  // pixels of a dot at distance 1, or everywhere in the orthographic view

        vec3 depth_color(float depth) {
            vec3 blue = vec3(0.2, 0.4, 1.0), green = vec3(0.1, 0.8, 0.4);
            vec3 yellow = vec3(1.0, 0.9, 0.2), pink = vec3(0.95, 0.55, 1.0);
            float t = 4.0 * fract((depth - u_bands.x) / u_bands.y);
            return t < 1.0 ? mix(blue, green, t) : t < 2.0 ? mix(green, yellow, t - 1.0)
                 : t < 3.0 ? mix(yellow, pink, t - 2.0) : mix(pink, blue, t - 3.0);
        }

        void main() {""").replace("v_color = a_color;", """v_color = a_color;
            if (u_bands.y > 0.0 && distance(a_color.rgb, vec3%s) > 0.01)
                v_color.rgb = depth_color(-(u_modelview * a_position).z) * max(a_color.r, max(a_color.g, a_color.b));
            """ % (SELECTED,)).replace("gl_PointSize = a_size;", "gl_PointSize = max(a_size, u_dot / gl_Position.w);")


@dataclass(frozen=True, eq=False)
class Layer:
    """A point cloud, or a mesh if it has triangles. Arrays are never modified, so undo can share them."""
    name: str
    points: np.ndarray
    normals: np.ndarray
    voxel: float
    color: np.ndarray
    triangles: np.ndarray | None = None
    visible: bool = True
    id: str = field(default_factory=lambda: uuid4().hex)  # stays the same when `replace` changes the layer
    parents: tuple[str, ...] = ()  # ids of the layers it was made from
    source: Path | None = None  # scan folder of a raw cloud
    editable: bool = False  # an edited copy, which further edits may change
    markers: np.ndarray = field(default_factory=lambda: np.empty((0, 10)))  # see `with_origin`

    @property
    def is_mesh(self):
        return self.triangles is not None

    @property
    def nbytes(self):
        return sum(x.nbytes for x in (self.points, self.normals, self.triangles, self.markers) if x is not None)


def sample_scans(paths):
    """Samples for `estimate`, or None if a scan is damaged; loading it will tell what is wrong."""
    try:
        return [estimate.sample(path, SAMPLE // len(paths) + 1) for path in paths]
    except (OSError, ValueError, IndexError):
        return None


def with_origin(markers):
    """Markers of `project.read_markers` with their position repeated in three more columns.

    These never change, so they identify a marker in all layers, even if only some of them were moved.
    """
    return np.hstack((markers, markers[:, :3]))


def transformed(layer, t):
    r = t[:3, :3]
    position, normal, rest = np.split(layer.markers, (3, 6), 1)
    return replace(layer, points=(layer.points @ r.T + t[:3, 3]).astype(np.float32),
                   normals=(layer.normals @ r.T).astype(np.float32),
                   markers=np.hstack((position @ r.T + t[:3, 3], normal @ r.T, rest)))


def marker_mesh(markers):
    """(vertices, triangles, vertex colors) of a black disk per marker, with a smaller white one in front of it."""
    corners = 24
    position, normal, diameter = (x[:, None] for x in np.split(markers[:, :7], (3, 6), 1))
    side = np.cross(normal, np.eye(3)[np.abs(normal).argmin(2)])  # any direction along the disk
    side /= np.linalg.norm(side, axis=2, keepdims=True)
    angle = np.linspace(0, 2 * np.pi, corners, endpoint=False)[:, None]
    rim = diameter / 2 * (np.cos(angle) * side + np.sin(angle) * np.cross(normal, side))
    # The diameter is that of the white dot. Both disks are raised a little, so that the surface does not cover them.
    vertices = np.concatenate((position + project.STICKER * rim + 0.05 * diameter * normal,
                               position + rim + 0.1 * diameter * normal))
    i = np.arange(1, corners - 1)
    fan = np.column_stack((np.zeros_like(i), i, i + 1))
    triangles = corners * np.arange(len(vertices))[:, None, None] + fan
    colors = np.repeat(np.float32([[0, 0, 0, 1], [1, 1, 1, 1]]), corners * len(markers), 0)
    return vertices.reshape(-1, 3).astype(np.float32), triangles.reshape(-1, 3), colors


def box_lines(points):
    """Ends of the short lines that form a dotted box around the points."""
    low, high = points.min(0), points.max(0)
    # shortcut: dots grow when zooming in, compute them in the shader if they should keep their size on the screen
    dot = np.linalg.norm(high - low) / 400 or 1
    corners = np.array(list(product(*zip(low, high))), np.float32)
    lines = []
    for axis in range(3):
        steps = np.linspace(low[axis], high[axis], 2 * max(1, round(float((high - low)[axis] / dot / 2))))
        for corner in corners[corners[:, axis] == low[axis]]:
            line = np.tile(corner, (len(steps), 1))
            line[:, axis] = steps
            lines.append(line)
    return np.concatenate(lines)


def last_projects_file():
    return QSettings(str(LAST_PROJECTS), QSettings.Format.IniFormat)


def last_projects():
    """Folders of the last projects, newest first. Empty if the file is missing or damaged."""
    return [Path(x) for x in last_projects_file().value("last_projects", [], list)]


def last_dir(key):
    """The folder a file dialog starts in, the home folder if the file is missing or damaged."""
    return Path(last_projects_file().value(key, "", str) or Path.home())


def find_manifest(folder):
    """The file that lists the layers of a saved project, or None."""
    return next((folder / name for name in (MANIFEST, OLD_MANIFEST) if (folder / name).exists()), None)


def is_folder_name(name):
    """Checked as on Windows everywhere, as projects are shared. Copying a scan deletes an old folder "….part"."""
    return not (name in ("", ".", "..") or re.search(r"[/\\:]|\.part$", name, re.I) or ntpath.isreserved(name))


def unique(name, taken):
    """`name`, or "name 2" and so on if taken(name)."""
    result, n = name, 1
    while taken(result):
        n += 1
        result = f"{name} {n}"
    return result


class LayerDelegate(QStyledItemDelegate):
    """Leaves room for the arrows. Qt also uses this rectangle to find clicks on the checkbox."""
    double_clicked = Signal(int)  # row; unlike the list's own signal not sent for the checkbox

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        option.rect = option.rect.adjusted(GUTTER, 0, 0, 0)

    def sizeHint(self, option, index):
        return super().sizeHint(option, index) + QSize(GUTTER, 0)

    def editorEvent(self, ev, model, option, index):
        handled = super().editorEvent(ev, model, option, index)  # True on the checkbox
        if not handled and ev.type() == QEvent.Type.MouseButtonDblClick and ev.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit(index.row())
        return handled


class DeleteKey:
    """For lists with a signal `delete_pressed`."""

    def event(self, ev):
        # While the list has the focus, Del belongs to it instead of the window's shortcut for deleting points.
        if ev.type() == QEvent.Type.ShortcutOverride and ev.matches(QKeySequence.StandardKey.Delete):
            ev.accept()
            return True
        return super().event(ev)

    def keyPressEvent(self, ev):
        if ev.matches(QKeySequence.StandardKey.Delete):
            self.delete_pressed.emit()
        else:
            super().keyPressEvent(ev)


class ScanTree(DeleteKey, QTreeWidget):
    delete_pressed = Signal()


class LayerList(DeleteKey, QListWidget):
    """The layers, with arrows from each one to those made from it."""
    delete_pressed = Signal()

    def __init__(self):
        super().__init__()
        self.links = []  # row of the parent, row of the child, color
        self.setItemDelegate(LayerDelegate(self))
        self.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)

    def paintEvent(self, ev):
        super().paintEvent(ev)
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for parent, child, color in self.links:
            a, b = (self.visualItemRect(self.item(row)) for row in (parent, child))
            x = a.left() + GUTTER - 3
            start = QPointF(x, a.center().y() + a.height() / 5)
            end = QPointF(x, b.center().y() - b.height() / 5)
            bulge = QPointF(min(12 + 8 * (child - parent), 1.2 * GUTTER), 0)  # the curve reaches 3/4 of this
            path = QPainterPath(start)
            path.cubicTo(start - bulge, end - bulge, end)
            path.moveTo(end + QPointF(-6, -4))
            path.lineTo(end)
            path.lineTo(end + QPointF(-6, 4))
            painter.setPen(QPen(color, 2))
            painter.drawPath(path)
        painter.end()


class Brush(QWidget):
    """Shows the brush above the 3D view, so that moving it does not redraw the points."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hide()
        self.radius = 20.0  # pixels
        self.stroke = []

    def extend(self, mouse):
        self.stroke += [mouse] if self.stroke else [mouse, mouse + QPointF(0.01, 0)]  # Qt skips lines without length

    def _center(self, mouse):
        return mouse

    def _draw_stroke(self, painter, color):
        painter.setPen(QPen(color, 2 * self.radius, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                            Qt.PenJoinStyle.RoundJoin))
        painter.drawPolyline(self.stroke)

    def paintEvent(self, ev):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.stroke:
            self._draw_stroke(painter, QColor(255, 40, 25, 90))
        mouse = self.mapFromGlobal(QCursor.pos())
        center = None if self.parent().childAt(mouse) else self._center(mouse.toPointF())  # not over the toolbar
        if center is not None:
            painter.setPen(QColor("white"))
            painter.drawEllipse(center, self.radius, self.radius)
        painter.end()

    def area(self):
        """Mask of the pixels under the stroke."""
        image = QImage(self.size(), QImage.Format.Format_Grayscale8)
        image.fill(0)
        painter = QPainter(image)
        self._draw_stroke(painter, QColor("white"))
        painter.end()
        rows = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
        return rows[:, :image.width()] > 0


class Sphere(Brush):
    """A brush that selects only around the points it snaps to, not what is behind them."""

    def __init__(self, parent):
        super().__init__(parent)
        self.centers = []  # of the stroke, in the world

    def extend(self, mouse):
        if not self.stroke:
            self.centers = []
        last = self.stroke[-1] if self.stroke else mouse
        super().extend(mouse)
        steps = math.ceil(QLineF(last, mouse).length() / (self.radius / 2)) or 1  # no gaps if the mouse is fast
        for i in range(1, steps + 1):
            center = self.parent().snap(last + (mouse - last) * (i / steps))
            if center is not None and not (self.centers and np.array_equal(center, self.centers[-1])):
                self.centers.append(center)

    def _center(self, mouse):
        if QApplication.mouseButtons() & (Qt.MouseButton.MiddleButton | Qt.MouseButton.RightButton):
            return None  # snapping after each step of moving the view would make it jerky
        center = self.parent().snap(mouse)
        if center is not None:
            x, y, _ = self.parent().on_screen(center[None])
            return QPointF(x[0], y[0])

    def _draw_stroke(self, painter, color):
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.WindingFill)
        x, y, _ = self.parent().on_screen(np.reshape(self.centers, (-1, 3)))
        for center in zip(x.tolist(), y.tolist()):
            path.addEllipse(QPointF(*center), self.radius, self.radius)
        painter.fillPath(path, color)

    def area(self):
        """Mask of the pixels under the stroke, and the centers and radii of the spheres in the world."""
        centers = np.unique(np.reshape(self.centers, (-1, 3)), axis=0)
        return super().area(), centers, np.broadcast_to(self.radius * self.parent().pixelSize(centers), len(centers))


class Outline(Brush):
    """Shows an area while its corners are placed; `stroke` holds the corners."""

    def _draw_stroke(self, painter, color):
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawPolygon(self.stroke)

    def paintEvent(self, ev):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._draw_stroke(painter, QColor(255, 40, 25, 90))
        painter.setPen(QColor("white"))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolyline(self.stroke)
        for corner in self.stroke:
            painter.drawEllipse(corner, 3, 3)
        if self.stroke:
            mouse = self.mapFromGlobal(QCursor.pos()).toPointF()
            painter.setPen(QPen(QColor("white"), 1, Qt.PenStyle.DotLine))
            painter.drawLine(self.stroke[-1], mouse)
            if len(self.stroke) > 1:  # else the same line again, which would fill the gaps between the dots
                painter.drawLine(mouse, self.stroke[0])
        painter.end()


class Cloud(gl.GLScatterPlotItem):
    """Points that can show their depth, see `View.bands`, and are drawn as dots of `diameter` mm, but at least `size` pixels."""

    def __init__(self, diameter, **kwds):
        super().__init__(**kwds)
        self.diameter = diameter

    def paint(self):
        program = self.getShaderProgram()
        with program:
            GL.glUniform2f(GL.glGetUniformLocation(program, "u_bands"), *self.view().bands())
            GL.glUniform1f(GL.glGetUniformLocation(program, "u_dot"), self.diameter * self.view().dot_scale())
        super().paint()


class View(gl.GLViewWidget):
    selected = Signal(object, Qt.KeyboardModifier)  # see `inside`; Shift adds to the selection, Ctrl subtracts
    dragged = Signal(QPointF, QPointF, bool)  # last and current mouse position, turn instead of move
    dropped = Signal()
    clicked = Signal(QPointF)  # without a selection tool

    def __init__(self):
        super().__init__()
        self.setBackgroundColor(30, 32, 36)
        self.selecting = self.brushing = self.outlining = self.orthographic = False
        self.depth_colors = False
        self.scale_points = True
        self.drag_from = None
        self.click = None  # where the left button went down without a selection tool, until the mouse moves away
        self.start = QPoint()
        self.band = QRubberBand(QRubberBand.Shape.Rectangle, self)
        self.circle = Brush(self)
        self.sphere = Sphere(self)
        self.brush = self.circle  # the one in use
        self.front = None  # see `front_points`
        self.markers = []  # positions of the shown markers, one array per layer
        self.outline = Outline(self)
        ends = np.zeros((12, 3), np.float32)
        # from the origin towards +X, -Y (the front), +Z, then the opposite directions; 100 m look endless and are still exact in float32
        ends[1::2] = 1e5 * np.concatenate([np.diag([1, -1, 1]), np.diag([-1, 1, -1])])
        colors = np.float32([[1, 0.2, 0.2, 1], [0.3, 0.9, 0.3, 1], [0.3, 0.5, 1, 1]] + 3 * [[0.5, 0.5, 0.5, 1]])
        self.setCameraPosition(azimuth=-45)  # the colored axes point towards the viewer
        self.axes = gl.GLLinePlotItem(pos=ends, color=colors.repeat(2, 0), mode="lines", glOptions="opaque")
        self.addItem(self.axes)

    def set_orthographic(self, on):
        self.orthographic = on
        self.update()

    def set_depth_colors(self, on):
        self.depth_colors = on
        self.update()

    def set_scale_points(self, on):
        self.scale_points = on
        self.update()

    def bands(self):
        """Distance of the view's center, whose color stays the same, and the depth after which the colors repeat."""
        return self.opts["distance"], BAND * self.pixelSize(self.opts["center"]) if self.depth_colors else 0

    def dot_scale(self):
        """Physical pixels per mm at distance 1 from the camera, or everywhere in the orthographic view.

        0 if scaling is switched off, which leaves the smallest size.
        """
        if not self.scale_points:
            return 0
        viewport = (0, 0, self.width(), self.height())
        return self.projectionMatrix(viewport, viewport)[0, 0] * self.deviceWidth() / 2

    def projectionMatrix(self, region, viewport):
        if not self.orthographic:
            return super().projectionMatrix(region, viewport)
        # shortcut: always the whole view, use `region` if pyqtgraph's itemsAt is ever needed
        distance = self.opts["distance"]
        x = distance * math.tan(math.radians(self.opts["fov"] / 2))  # same scale at the center as in perspective
        y = x * viewport[3] / viewport[2]
        m = QMatrix4x4()
        m.ortho(-x, x, -y, y, -1000 * distance, 1000 * distance)  # also what is behind the camera
        return m

    def pixelSize(self, pos):
        return super().pixelSize(self.opts["center"] if self.orthographic else pos)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.circle.resize(self.size())
        self.sphere.resize(self.size())
        self.outline.resize(self.size())

    def leaveEvent(self, ev):
        self.brush.update()
        super().leaveEvent(ev)

    def wheelEvent(self, ev):
        if self.brushing and ev.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            delta = ev.angleDelta().x() or ev.angleDelta().y()  # some systems turn Shift+wheel sideways
            self.brush.radius = min(max(self.brush.radius * 1.001 ** delta, 2), 500)
            self.brush.update()
        else:
            super().wheelEvent(ev)

    def mousePressEvent(self, ev):
        tool = self.selecting or self.brushing or self.outlining
        self.click = ev.position() if ev.button() == Qt.MouseButton.LeftButton and not tool else None
        if self.selecting and ev.button() == Qt.MouseButton.LeftButton:
            self.start = ev.position().toPoint()
            self.band.setGeometry(QRect(self.start, QSize()))
            self.band.show()
        elif self.brushing and ev.button() == Qt.MouseButton.LeftButton:
            self.brush.stroke = []
            self.brush.extend(ev.position())
            self.brush.update()
        elif (self.outlining and ev.button() == Qt.MouseButton.LeftButton
              and ev.modifiers() & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier)):
            self.mousePos = ev.position()
            self.outline.stroke.append(ev.position())
            self.outline.update()
        elif not tool and ev.button() == Qt.MouseButton.RightButton:
            self.drag_from = ev.position()
        else:
            super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        self.brush.update()
        self.outline.update()
        if self.click and (ev.position() - self.click).manhattanLength() >= QApplication.startDragDistance():
            self.click = None
        if self.band.isVisible():
            self.band.setGeometry(QRect(self.start, ev.position().toPoint()).normalized())
        elif self.brush.stroke:
            self.brush.extend(ev.position())
        elif self.outline.stroke and ev.buttons() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            self.mousePos = ev.position()  # moving during a click must not turn the view
        elif self.drag_from is not None:
            self.dragged.emit(self.drag_from, ev.position(), bool(ev.modifiers() & Qt.KeyboardModifier.ShiftModifier))
            self.drag_from = ev.position()
        elif ev.buttons() == Qt.MouseButton.MiddleButton:  # pyqtgraph would move along the ground, not the screen
            delta = ev.position() - self.mousePos
            self.mousePos = ev.position()
            self.pan(delta.x(), delta.y(), 0, relative="view")
        elif (self.selecting or self.brushing or self.outlining) and ev.buttons() == Qt.MouseButton.RightButton:
            left = Qt.MouseButton.LeftButton  # turns the view, but selects while one of these tools is on
            super().mouseMoveEvent(QMouseEvent(ev.type(), ev.position(), ev.globalPosition(), ev.button(), left, ev.modifiers()))
        else:
            super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        self.mousePos = ev.position()  # else the view jumps if another button is still down
        if self.band.isVisible() and ev.button() == Qt.MouseButton.LeftButton:
            self.band.hide()
            self.selected.emit(self.band.geometry(), ev.modifiers())
        elif self.brush.stroke and ev.button() == Qt.MouseButton.LeftButton:
            area = self.brush.area()
            self.brush.stroke = []
            self.brush.update()
            self.selected.emit(area, ev.modifiers())
        elif self.drag_from is not None and ev.button() == Qt.MouseButton.RightButton:
            self.drag_from = None
            self.dropped.emit()
        elif self.click and ev.button() == Qt.MouseButton.LeftButton:
            self.click = None
            self.clicked.emit(ev.position())
        else:
            super().mouseReleaseEvent(ev)

    def keyReleaseEvent(self, ev):
        if ev.key() in (Qt.Key.Key_Shift, Qt.Key.Key_Control) and self.outline.stroke:
            area = self.outline.area()
            self.clear_outline()
            self.selected.emit(area, Qt.KeyboardModifier.ControlModifier if ev.key() == Qt.Key.Key_Control
                               else Qt.KeyboardModifier.NoModifier)
        super().keyReleaseEvent(ev)

    def focusOutEvent(self, ev):
        self.clear_outline()  # the release of the key would go elsewhere
        super().focusOutEvent(ev)

    def clear_outline(self):
        self.outline.stroke = []
        self.outline.update()

    def drag_transform(self, center, start, end, turn):
        """4x4 transform that moves something at `center` along with the mouse, or turns it like a picture on the screen."""
        right, up, out = np.array(self.viewMatrix().copyDataTo()).reshape(4, 4)[:3, :3]  # out of the screen
        center = QVector3D(*center.tolist())
        t = QMatrix4x4()
        if turn:
            viewport = (0, 0, self.width(), self.height())
            p = (self.projectionMatrix(viewport, viewport) * self.viewMatrix()).map(center)
            pivot = QPointF((p.x() + 1) / 2 * self.width(), (1 - p.y()) / 2 * self.height())
            t.translate(center)
            t.rotate(QLineF(pivot, start).angleTo(QLineF(pivot, end)), QVector3D(*out.tolist()))
            t.translate(-center)
        else:
            delta = end - start
            t.translate(QVector3D(*((delta.x() * right - delta.y() * up) * self.pixelSize(center)).tolist()))
        return np.array(t.copyDataTo()).reshape(4, 4)

    def on_screen(self, points):
        """(x, y, w) of the points in the widget; those with w <= 0 are behind the camera."""
        viewport = (0, 0, self.width(), self.height())
        matrix = self.projectionMatrix(viewport, viewport) * self.viewMatrix()
        m = np.array(matrix.data(), np.float32).reshape(4, 4)  # transposed: Qt stores columns
        p = points @ m[:3] + m[3]
        w = p[:, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            x = (p[:, 0] / w + 1) / 2 * self.width()
            y = (1 - p[:, 1] / w) / 2 * self.height()
        return x, y, w

    def _towards_viewer(self):
        return np.array(self.viewMatrix().copyDataTo(), np.float32).reshape(4, 4)[2, :3]

    def front_points(self):
        """Position of the frontmost drawn point or marker in each pixel, or NaN. Kept until the camera or these change."""
        width, height = self.width(), self.height()
        viewport = (0, 0, width, height)
        camera = width, height, (self.projectionMatrix(viewport, viewport) * self.viewMatrix()).data()
        if self.front is None or self.front[0] != camera:
            points = np.concatenate([np.empty((0, 3), np.float32), *self.markers]
                                    + [x.pos for x in self.items if isinstance(x, gl.GLScatterPlotItem) and x.visible()])
            x, y, w = self.on_screen(points)
            shown = (w > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
            points = points[shown]
            pixel = y[shown].astype(int) * width + x[shown].astype(int)
            height_above = points @ self._towards_viewer()
            nearest = np.full(width * height, -np.inf, np.float32)
            np.maximum.at(nearest, pixel, height_above)
            first = height_above == nearest[pixel]
            image = np.full((width * height, 3), np.nan, np.float32)
            image[pixel[first]] = points[first]
            self.front = camera, image.reshape(height, width, 3)
        return self.front[1]

    def snap(self, mouse):
        """Position of the drawn point closest to the mouse on the screen, or None if there is none near it.

        Points a few pixels further away win if they are in front, as the gaps of a surface show what is behind it.
        """
        x, y = math.floor(mouse.x()), math.floor(mouse.y())
        left, top = max(x - SNAP, 0), max(y - SNAP, 0)
        near = self.front_points()[top:max(y + SNAP + 1, 0), left:max(x + SNAP + 1, 0)]
        rows, columns = np.nonzero(~np.isnan(near[:, :, 0]))
        distance = np.hypot(rows + top - y, columns + left - x)
        if not (distance <= SNAP).any():
            return None
        candidates = near[rows, columns][distance <= distance.min() + 4]
        return candidates[(candidates @ self._towards_viewer()).argmax()]

    def pick(self, mouse, drawn):
        """The layer at the mouse, or None if there is none near it. Chooses like `snap`, but also finds meshes.

        `drawn` has (layer, points, triangles or None) for everything that is visible.
        """
        found = []  # distance to the mouse on the screen, height towards the viewer, index in `drawn`
        for i, (_, points, triangles) in enumerate(drawn):
            x, y, w = self.on_screen(points)
            x, y = x - mouse.x(), y - mouse.y()
            near = (w > 0) & (np.hypot(x, y) <= SNAP)
            found.append((np.hypot(x[near], y[near]), points[near] @ self._towards_viewer(), np.full(near.sum(), i)))
            if triangles is not None:  # those under the mouse, as their corners can be far from it
                (ax, bx, cx), (ay, by, cy) = x[triangles.T], y[triangles.T]
                with np.errstate(invalid="ignore"):
                    weights = np.stack([bx * cy - by * cx, cx * ay - cy * ax, ax * by - ay * bx], 1)
                hit = ((weights >= 0).all(1) | (weights <= 0).all(1)) & weights.any(1) & (w[triangles] > 0).all(1)
                corners = triangles[hit]
                weights = weights[hit] / w[corners]  # undoes the perspective
                heights = (weights * (points[corners] @ self._towards_viewer())).sum(1) / weights.sum(1)
                found.append((np.zeros(len(corners)), heights, np.full(len(corners), i)))
        if not sum(len(x[0]) for x in found):
            return None
        distance, height, index = map(np.concatenate, zip(*found))
        return drawn[index[np.where(distance <= distance.min() + 4, height, -np.inf).argmax()]][0]

    def inside(self, points, area):
        """Mask of the points inside an area of the widget: a QRect, a mask of its pixels, or see `Sphere.area`."""
        if isinstance(area, tuple):
            pixels, centers, radii = area
            mask = self.inside(points, pixels)
            if not mask.any():
                return mask
            points = points[mask]
            axis = np.ptp(centers, axis=0).argmax()  # sorted along it, each sphere needs only a slice of the points
            order = points[:, axis].argsort()
            points = points[order]
            starts = np.searchsorted(points[:, axis], centers[:, axis] - radii)
            ends = np.searchsorted(points[:, axis], centers[:, axis] + radii, "right")
            near = np.zeros(len(points), bool)
            for center, radius, start, end in zip(centers, radii, starts, ends):
                near[order[start:end]] |= ((points[start:end] - center) ** 2).sum(1) <= radius ** 2
            mask[mask] = near
            return mask
        x, y, w = self.on_screen(points)
        if isinstance(area, QRect):
            return (w > 0) & (x >= area.left()) & (x <= area.right()) & (y >= area.top()) & (y <= area.bottom())
        mask = (w > 0) & (x >= 0) & (x < area.shape[1]) & (y >= 0) & (y < area.shape[0])
        mask[mask] = area[y[mask].astype(int), x[mask].astype(int)]
        return mask

    def look_at(self, points):
        low, high = points.min(0), points.max(0)
        self.setCameraPosition(pos=QVector3D(*((low + high) / 2).tolist()), distance=1.5 * float(np.linalg.norm(high - low)))


class ImportDialog(QDialog):
    def __init__(self, parent, groups):
        super().__init__(parent)
        self.setWindowTitle("Import from scanner")
        self.resize(520, 420)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Scan", "Date", "Size"])
        for group, scans in groups.items():
            top = QTreeWidgetItem(self.tree, [group])
            top.setFlags(top.flags() | Qt.ItemFlag.ItemIsAutoTristate | Qt.ItemFlag.ItemIsUserCheckable)
            for scan in scans:
                item = QTreeWidgetItem(top, [scan["Name"], str(scan.get("DateTime", "")),
                                             f"{scan.get('Size', 0) / 1e6:.0f} MB"])
                item.setCheckState(0, Qt.CheckState.Unchecked)
                item.setData(0, Qt.ItemDataRole.UserRole, (group, scan["Name"], scan["Path"]))
        self.tree.expandAll()
        self.tree.resizeColumnToContents(0)
        self.tree.resizeColumnToContents(1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.tree)
        layout.addWidget(buttons)

    def chosen(self):
        tops = (self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount()))
        items = (top.child(i) for top in tops for i in range(top.childCount()))
        return [i.data(0, Qt.ItemDataRole.UserRole) for i in items if i.checkState(0) == Qt.CheckState.Checked]


class AlignDialog(QDialog):
    def __init__(self, parent, text):
        super().__init__(parent)
        self.setWindowTitle("Align visible to selected")
        self.label = QLabel(text, textFormat=Qt.TextFormat.PlainText)
        self.mode = QComboBox()
        self.mode.addItems(["Geometry-based Alignment", "Marker-based Alignment"])
        self.mode.setToolTip("Geometry: fits the shapes of the surfaces.\n"
                             "Markers: fits the position, direction and size of the reference markers, e.g. for flat or\n"
                             "symmetric parts. Markers without a partner in the other scan are ignored.")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QFormLayout(self)
        layout.addRow(self.label)
        layout.addRow("Mode:", self.mode)
        layout.addRow(buttons)


class MarkerDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Clean-up Surface under Markers")
        self.front = QDoubleSpinBox(decimals=1, maximum=100, singleStep=0.5, value=1)
        self.back = QDoubleSpinBox(decimals=1, maximum=100, singleStep=0.5, value=2)
        self.expand = QDoubleSpinBox(decimals=2, maximum=100, singleStep=0.25, value=0.75)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QFormLayout(self)
        layout.addRow("Distance in front of the marker face in mm:", self.front)
        layout.addRow("Distance behind the marker face in mm:", self.back)
        layout.addRow("Marker radius expansion in mm:", self.expand)
        layout.addRow(buttons)


class MeshDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Build Mesh")
        self.holes = QDoubleSpinBox(decimals=1, maximum=10000)
        self.pieces = QDoubleSpinBox(decimals=2, maximum=100, singleStep=0.5, value=1)
        self.repair = QCheckBox("Repair point cloud artifacts from tracking markers")
        self.repair.setToolTip("Runs Clean-up Surface under Markers with its suggested values first.\n"
                               "The cleaned cloud is kept as a separate checkpoint. Needs visible clouds with markers.")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QFormLayout(self)
        layout.addRow(QLabel("Close holes up to this width (0 leaves them open). The surface there is a guess.\n"
                             "A width larger than the part also closes an open bottom."))
        layout.addRow("Width in mm:", self.holes)
        layout.addRow(QLabel("\nRemove loose pieces with less than this share of the largest piece's area (0 keeps all).\n"
                             "This removes floating points, but also small parts that are not connected to the rest."))
        layout.addRow("Area in %:", self.pieces)
        layout.addRow(self.repair)
        layout.addRow(buttons)


class LicenseDialog(QDialog):
    """The licenses of the libraries, which have to come with every copy of them."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Licenses")
        self.resize(900, 650)
        self.text = QPlainTextEdit(Path(__file__).with_name("licenses.txt").read_text(encoding="utf-8"), readOnly=True)
        layout = QVBoxLayout(self)
        layout.addWidget(self.text)


class ProgressDialog(QDialog):
    """Blocks the window during background work. Closing it only asks to cancel; `MainWindow` hides it."""
    cancelled = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Gitterknecht")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setMinimumWidth(420)
        self.label = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.bar = QProgressBar()
        self.button = QPushButton("Cancel")
        self.button.clicked.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.label)
        layout.addWidget(self.bar)
        layout.addWidget(self.button, 0, Qt.AlignmentFlag.AlignRight)

    def start(self, text):
        self.label.setText(text)
        self.bar.setRange(0, 0)
        self.button.setText("Cancel")
        self.button.setEnabled(True)

    def reject(self):  # also called for Esc and the window's close button
        self.button.setText("Cancelling…")
        self.button.setEnabled(False)
        self.cancelled.emit()


class ToolBar(QWidget):
    """Islands of icon buttons that float at the left edge of the 3D view, in more columns if it is too low for one."""

    def __init__(self, view):
        super().__init__(view)
        self.buttons = {}  # action -> its button
        self.islands = []  # (frame, its buttons and the lines between their groups, in order)
        self.setAttribute(Qt.WidgetAttribute.WA_NoMousePropagation)  # clicks next to the buttons must not select points
        self.setCursor(Qt.CursorShape.ArrowCursor)  # not the cross of the selection tools
        self.setStyleSheet("""
            #island { background: #f0f0f0; border: 1px solid #c4c8ce; border-radius: 10px; }
            QToolButton { border: 1px solid transparent; border-radius: 6px; }
            QToolButton:hover:enabled { background: #dde3ea; border-color: #c4c8ce; }
            QToolButton:pressed, QToolButton:checked { background: #cfe3fb; border-color: #1f7ae0; }
            #line { background: #c4c8ce; margin: 3px 0; }""")
        self.addIsland()
        view.installEventFilter(self)

    def addIsland(self):
        """The following buttons go into a new island."""
        island = QFrame(self, objectName="island")
        layout = QGridLayout(island)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(2)
        self.islands.append((island, []))

    def addAction(self, action):
        super().addAction(action)
        button = self.buttons[action] = QToolButton()
        button.setDefaultAction(action)
        button.setIconSize(QSize(28, 28))
        button.setFixedSize(40, 40)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # else the keys would go to the button
        self.islands[-1][1].append(button)

    def addSeparator(self):
        line = QFrame(objectName="line")
        line.setFixedHeight(7)  # with its margin
        self.islands[-1][1].append(line)

    def arrange(self):
        height = self.parent().height()
        for columns in range(1, 5):
            for island, widgets in self.islands:
                row = column = 0
                for widget in widgets:
                    if widget.objectName() == "line":
                        row += column > 0
                        island.layout().addWidget(widget, row, 0, 1, columns)
                        row, column = row + 1, 0
                    else:
                        island.layout().addWidget(widget, row, column)
                        row, column = (row, column + 1) if column + 1 < columns else (row + 1, 0)
            sizes = [island.sizeHint() for island, _ in self.islands]
            width = max(size.width() for size in sizes)
            area = QRegion()
            x = y = 0
            for (island, _), size in zip(self.islands, sizes):
                if x + size.width() > width:  # else it fits next to the previous island
                    x, y = 0, area.boundingRect().height() + ISLAND_GAP
                island.setGeometry(QRect(QPoint(x, y), size))
                area = area.united(island.geometry())
                x += size.width() + ISLAND_GAP
            if area.boundingRect().height() <= height - 12:
                break
        self.resize(area.boundingRect().size())
        self.setMask(area)  # the mouse reaches the view between the islands
        self.move(12, max((height - self.height()) // 2, 0))

    def eventFilter(self, view, ev):
        if ev.type() == QEvent.Type.Resize:
            self.arrange()
        return False

    def enterEvent(self, ev):
        self.parent().brush.update()  # hides the circle
        super().enterEvent(ev)


class MainWindow(QMainWindow):
    finished = Signal(object, object, object)  # callback, result, error
    progressed = Signal(int, str)
    scanner_checked = Signal(object)  # Scanner.status(), or None if disconnected

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Gitterknecht")
        self.resize(1280, 800)
        self.layers, self.history = [], []
        self.folder = None  # of the project
        self.projects_dir = last_dir("projects_dir")  # parent of the last opened project, kept after closing it
        self.import_dir = last_dir("import_dir")  # parent of the last folder added by Import Project
        self.export_dir = last_dir("export_dir")  # folder of the last export
        self.lock = self.opening = None  # locks of this project, and of one that is being opened
        self.clean = []  # the layers as last saved or loaded
        self.saved = {}  # layer id -> its points and file name in the last save
        self.scans = {}  # scan folder -> its copy in the project
        self.scan_sizes = {}  # scan folder in the project -> bytes, as listed
        self.checkpoint_size = 0  # bytes of the saved layers
        self.items = {}  # visible layer -> its item in the view
        self.drawn = {}  # visible layer -> bytes its item needs in addition to the layer
        self.marker_items = {}  # visible layer with markers -> the item for these
        self.boxes = {}  # highlighted visible layer -> the box around it
        self.selection = {}  # layer -> mask of its points
        self.marker_selection = {}  # layer -> mask of its markers
        self.drag = None  # while dragging: layers to move, all layers, center, transform so far
        self.dropped = []  # the layers as the last drag left them
        self.busy = False
        self.cancelled = False  # the running work; also read by its thread
        self.partial = ()  # files or folders to delete if the running work does not finish
        self.pool = ProcessPoolExecutor(1)
        self.dialog = ProgressDialog(self)
        self.dialog.cancelled.connect(self.cancel)
        self.dialog_delay = QTimer(self, interval=300, singleShot=True)  # no flicker for quick work
        self.dialog_delay.timeout.connect(self.dialog.show)
        self.finished.connect(self._finish)
        self.progressed.connect(self._progress)
        self.scanner_lock = threading.Lock()  # only one connection at a time is possible
        self.scanner_checked.connect(self._show_scanner)
        self.countdown = QTimer(self, interval=1000)
        self.countdown.timeout.connect(self._show_time_left)
        self.loading = None  # text, expected end of this scan, seconds for the scans after it

        self.view = View()
        self.view.selected.connect(self.select)
        self.view.dragged.connect(self.drag_layers)
        self.view.dropped.connect(self.drop_layers)
        self.view.clicked.connect(self.pick_layer)
        self.bar = ToolBar(self.view)
        self.setCentralWidget(self.view)
        self.list = LayerList()
        self.list.itemChanged.connect(self._toggled)
        self.list.itemSelectionChanged.connect(self.draw_boxes)
        self.list.itemSelectionChanged.connect(self._lock_tools)
        self.list.delete_pressed.connect(self.remove)
        self.list.itemDelegate().double_clicked.connect(self._show_checkpoint)
        self.list.customContextMenuRequested.connect(self._layer_menu)
        self.scan_tree = ScanTree()
        self.scan_tree.setHeaderLabels(["Scan", "Size"])
        self.scan_tree.header().setStretchLastSection(False)
        self.scan_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.scan_tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.scan_tree.setSelectionMode(QTreeWidget.SelectionMode.ExtendedSelection)
        self.scan_tree.delete_pressed.connect(self._delete_scans)
        self.scan_tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.scan_tree.customContextMenuRequested.connect(self._scan_menu)
        self.scan_total, self.layer_total = QLabel(), QLabel()
        self.layer_total.setWordWrap(True)  # else the text limits how narrow the lists can be
        self._show_scans()
        ram_timer = QTimer(self)
        ram_timer.timeout.connect(self._show_total)  # also changes while drawing and in the worker process
        ram_timer.start(1000)
        docks = []
        for title, content, total in (("Raw scans", self.scan_tree, self.scan_total),
                                      ("Checkpoints", self.list, self.layer_total)):
            widget = QWidget()
            layout = QVBoxLayout(widget)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
            layout.addWidget(content)
            total.setContentsMargins(4, 2, 4, 2)
            layout.addWidget(total)
            dock = QDockWidget(title)
            dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
            dock.setWidget(widget)
            self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
            docks.append(dock)
        self.resizeDocks(docks, [150, 600], Qt.Orientation.Vertical)
        self.resizeDocks(docks, [300, 300], Qt.Orientation.Horizontal)  # the line above alone makes them tiny

        file, device, trimming, alignment, meshing, view, about = (self.menuBar().addMenu(x) for x in (
            "&File", "&Device", "&Trimming", "&Alignment", "&Meshing", "&View", "A&bout"))
        about.addAction("About Gitterknecht", lambda: self.about())
        about.addAction("Licenses", lambda: LicenseDialog(self).exec())

        def add_tool(a, icon, name, tip, key=None):
            a.setIcon(QIcon(str(TOOL_ICONS / f"{icon}.svg")))
            a.setIconVisibleInMenu(False)
            tip = html.escape(tip).replace("\n", "<br>")
            a.setToolTip(f"<b>{name}</b>{f' ({QKeySequence(key).toString()})' if key else ''}<br>{tip}")
            self.bar.addAction(a)

        def action(menu, text, slot, tip, key=None, checkable=False, icon=None):
            a = QAction(text, self, checkable=checkable)
            a.setToolTip(tip)
            if key:
                a.setShortcut(QKeySequence(key))
                a.setToolTip(f"{tip} ({QKeySequence(key).toString()})")
                a.setIconText(a.iconText())  # the name without the shortcut
                a.setText(f"{text} ({QKeySequence(key).toString()})\t")  # the tab hides Qt's own shortcut column
            (a.toggled if checkable else a.triggered).connect(slot if checkable else lambda: slot())
            if icon:
                add_tool(a, icon, text, tip, key)
            menu.addAction(a)
            return a

        action(file, "New Project", self.new_project, "Close this project and choose a folder for a new one", "Ctrl+N")
        action(file, "Import Project…", self.import_project,
               "Copy the checkpoints and scans of a saved project, or scans of EXScan, into this project", "Ctrl+I")
        file.addSeparator()
        action(file, "Open…", self.open, "Open a saved project, or add a scan or a group of scans from disk", "Ctrl+O")
        self.last_menu = file.addMenu("Last Projects")
        file.aboutToShow.connect(self._fill_last_menu)
        file.addSeparator()
        action(file, "Save", self.save, "Save all checkpoints and the raw scans in the project folder", "Ctrl+S")
        self.export_action = action(
            file, "Export…", self.export, "Save the highlighted checkpoints as files for other programs", "Ctrl+E")
        file.addSeparator()
        action(file, "Close Project", self.close_project, "Remove all checkpoints from the window; saved files stay")
        action(file, "Exit", self.close, "Quit the program")
        self.scanner_lines = [device.addAction(text) for text in ("Disconnected", "Battery", "Storage")]
        for line in self.scanner_lines:
            line.setEnabled(False)  # only information
        self._show_scanner(None)
        device.aboutToShow.connect(self._check_scanner)
        device.addSeparator()
        action(device, "Import…", self.import_scans, "Copy scans from the scanner by USB")
        device.addSeparator()
        self.trim_import = device.addAction("Import Geometry only")
        self.trim_import.setCheckable(True)
        self.trim_import.setChecked(True)
        self.trim_import.setToolTip("Leave out texture photos and points marked as background or deleted.\n"
                                    "This makes the copy much smaller; the files on the scanner stay as they are.")
        device.setToolTipsVisible(True)
        self.moves_scene = False  # what the right mouse button moves while no selection tool is on
        drag_tip = ("Drag with the right mouse button to move parallel to the screen, with Shift to turn like a picture on the screen.\n"
                    "Rotate the view with the left button, then move and turn from other sides.")
        self.move_actions = []
        for scene, icon, name, tip in (
                (False, "transform-selected", "Transform selected",
                 "Move the highlighted visible cloud or mesh, e.g. if Align visible to selected fails.\n"
                 f"{drag_tip}\nFit a cloud exactly with Locally Align selected afterwards."),
                (True, "transform-scene", "Transform scene",
                 f"Move all clouds and meshes together, also the hidden ones.\n{drag_tip}")):
            a = QAction(name, self, checkable=True)
            a.triggered.connect(lambda _, scene=scene: self._use_move(scene))
            add_tool(a, icon, name, f"{tip}\nM switches between Transform selected and Transform scene.")
            self.move_actions.append(a)
        self.move_actions[0].setChecked(True)

        def switch_move():
            if not self.busy and self.move_actions[0].isEnabled():
                self._set_move(not self.moves_scene)

        QShortcut("M", self, switch_move).setAutoRepeat(False)
        self.bar.addIsland()
        self.select_action = action(trimming, "Rectangle select", self._set_tool,
                                    "Drag a rectangle to select points and markers in all visible clouds; "
                                    "Shift adds, Ctrl subtracts", "S", True, icon="select-rectangle")
        self.brush_action = action(trimming, "Circle select", self._set_tool,
                                   "Paint over points and markers in all visible clouds to select them; "
                                   "Shift adds, Ctrl subtracts, Shift+wheel changes the size", "C", True, icon="select-circle")
        self.sphere_action = action(trimming, "Sphere select", self._set_tool,
                                    "Paint over points and markers in all visible clouds to select them, but not what is behind them.\n"
                                    "The sphere snaps to the frontmost point near the mouse.\n"
                                    "Shift adds, Ctrl subtracts, Shift+wheel changes the size", "B", True, icon="select-sphere")
        self.outline_action = action(trimming, "Area select", self._set_tool,
                                     "Hold Shift and click the corners of an area; "
                                     "releasing Shift selects its points and markers in all visible clouds; "
                                     "Ctrl instead of Shift subtracts them", "R", True, icon="select-area")
        tools = self.tools = QActionGroup(self)
        tools.setExclusionPolicy(QActionGroup.ExclusionPolicy.ExclusiveOptional)
        for tool in self.select_action, self.brush_action, self.sphere_action, self.outline_action:
            tools.addAction(tool)
        self.mode = self.brush_action  # the last selection tool, for Space

        def exit_tool():
            if tools.checkedAction():
                tools.checkedAction().setChecked(False)

        QShortcut("Esc", self, exit_tool)
        QShortcut("Shift+Esc", self, exit_tool)  # while placing the corners of an area

        def toggle_tool():
            if not self.busy and (self.mode.isEnabled() or self.mode.isChecked()):  # a locked tool can still be left
                self.mode.toggle()

        QShortcut("Space", self, toggle_tool).setAutoRepeat(False)
        self.bar.addSeparator()
        self.delete_action = action(
            trimming, "Delete selected", lambda: self.trim(False),
            "Remove the selected points, and the selected markers from all checkpoints", "Del", icon="delete-selected")
        self.keep_action = action(
            trimming, "Keep selected", lambda: self.trim(True), "Remove all points that are not selected; markers stay",
            "Shift+Del", icon="keep-selected")
        action(trimming, "Undo", self.undo, "Undo the last change", "Ctrl+Z")
        self.bar.addSeparator()
        self.align_action = action(
            alignment, "Align visible to selected", self.align,
            "Find the position of all visible clouds automatically.\n"
            "The highlighted cloud stays in place, or the first visible one if the highlighted checkpoint is hidden or a mesh.\n"
            "The others are moved onto it one after the other. You are asked before they are moved,\n"
            "and can choose to align by the reference markers instead of the shape.\n"
            "Clouds with too little overlap or too few matching markers are not moved.", icon="align-visible")
        self.refine_action = action(
            alignment, "Locally Align selected", self.refine,
            "Fit the highlighted cloud exactly, after placing it roughly with Transform selected.\n"
            "Only this cloud is moved, onto the visible cloud it overlaps most.\n"
            "Hide the other clouds to choose the target yourself.", icon="align-local")
        self.merge_action = action(
            alignment, "Merge visible", self.merge,
            "Combine the visible clouds into one new cloud and hide the originals.\n"
            "This does not move them, so align them first.", icon="merge-visible")
        self.bar.addSeparator()
        self.clean_action = action(
            meshing, "Clean-up Surface under Markers", self.remove_markers,
            "Combine the visible clouds into one new cloud without the points on and under the reference markers.\n"
            "A smooth surface fitted to the points around each marker takes their place.\n"
            "This also switches off View > Markers, to show the result.\n"
            "The originals are hidden, not changed; double click a checkpoint to compare.", icon="clean-markers")
        self.resample_action = action(
            meshing, "Resample visible", self.resample,
            "Combine the visible clouds into one new cloud with fewer points and less noise, to build a mesh faster.\n"
            "The originals are hidden, not changed; double click a checkpoint to compare.", icon="resample-visible")
        self.bar.addIsland()
        self.build_action = action(
            meshing, "Build Mesh", self.mesh, "Create a surface from the visible clouds", icon="build-mesh")
        self.bar.addIsland()
        self.smooth_action = action(
            meshing, "Smooth Mesh", self.smooth, "Remove scanner noise from the highlighted visible mesh, but keep its edges; "
            "repeat for more", icon="smooth-mesh")
        self.simplify_action = action(
            meshing, "Simplify Mesh", self.simplify, "Halve the number of triangles of the highlighted visible mesh, "
            "mostly in flat areas; repeat for more.\nUse Smooth Mesh first, as noise makes flat areas look detailed.", icon="simplify-mesh")
        self.bar.arrange()

        # Num+5 switches between the two, so it cannot be the shortcut of either
        orthographic = action(view, "Orthographic (Num+5)", self.view.set_orthographic,
                              "Show everything at the same scale, no matter how far away", checkable=True)
        perspective = action(view, "Perspective (Num+5)", lambda on: self.view.set_orthographic(not on),
                             "Show distant parts smaller", checkable=True)
        projections = QActionGroup(self)
        projections.addAction(orthographic)
        projections.addAction(perspective)
        perspective.setChecked(True)
        QShortcut("Num+5", self, lambda: (perspective if orthographic.isChecked() else orthographic).setChecked(True))
        view.addSeparator()
        for name, key, azimuth, elevation in (  # as in Blender: the front is towards -Y, Z is up
                ("Front", "Num+1", -90, 0), ("Back", "Ctrl+Num+1", 90, 0),
                ("Right", "Num+3", 0, 0), ("Left", "Ctrl+Num+3", 180, 0),
                ("Top", "Num+7", -90, 90), ("Bottom", "Ctrl+Num+7", -90, -90)):
            action(view, name, lambda a=azimuth, e=elevation: self.view.setCameraPosition(azimuth=a, elevation=e),
                   f"Look at the {name.lower()} side", key)
        view.addSeparator()
        action(view, "Axis cross", self.view.axes.setVisible,
               "Show the origin and the axes: +X (red), -Y (green, towards the front) and +Z (blue), gray in the opposite direction",
               checkable=True).setChecked(True)
        action(view, "Depth colors", self.view.set_depth_colors,
               "Color points by their distance from the viewer, to find points that float above a surface.\n"
               "Look straight at the surface: it gets an even color, and floating points a different one.\n"
               "The colors repeat, more often when zoomed in. Zoom a little to find points that match by chance.",
               "D", True)
        self.point_action, self.mesh_action, self.marker_action = shown = [
            action(view, name, self._show_kinds, f"Show the {what} of the visible checkpoints", checkable=True)
            for name, what in (("Points", "point clouds"), ("Meshes", "meshes"), ("Markers", "reference markers"))]
        for a in shown:
            a.setChecked(True)
        view.addSeparator()
        action(view, "Scale points with zoom", self.view.set_scale_points,
               "Draw points larger when zoomed in, so that they still look like a surface.\n"
               "Switch this off to draw all points equally small.", checkable=True).setChecked(True)

        self.message = QLabel("Open a project or a scan folder, or import scans from the scanner.")
        self.statusBar().addWidget(self.message, 1)

    # --- background work ---

    def _start(self, text, partial=()):
        self.busy, self.cancelled, self.partial = True, False, partial
        self.bar.setEnabled(False)
        self.menuBar().setEnabled(False)  # otherwise the shortcuts keep working
        self.dialog.start(text)
        if not self.dialog.isVisible() and not self.dialog_delay.isActive():
            self.dialog_delay.start()

    def run(self, text, done, function, *args, partial=()):
        """Run a function of `process` in the worker process, then done(result) here.

        If it fails or is cancelled, the paths in `partial` are deleted.
        """
        self._start(text, partial)

        def report(future):
            try:
                result, error = future.result(), None
            except BaseException as e:  # including CancelledError
                result, error = None, e
            self.finished.emit(done, result, error)

        try:
            future = self.pool.submit(function, *args)
        except BrokenProcessPool:  # the worker died earlier, e.g. out of memory
            self.pool = ProcessPoolExecutor(1)
            future = self.pool.submit(function, *args)
        future.add_done_callback(report)

    def run_thread(self, text, done, function):
        """The same for functions that mostly wait for USB. Long ones must stop when `cancelled` is set."""
        self._start(text)

        def work():
            try:
                result, error = function(), None
            except Exception as e:
                result, error = None, e
            self.finished.emit(done, result, error)

        threading.Thread(target=work, daemon=True).start()

    def cancel(self):
        """Stop the running work. `_finish` follows once it has really ended and its files are closed."""
        self.cancelled = True
        self.pool.terminate_workers()
        self.pool = ProcessPoolExecutor(1)

    def _hide_dialog(self):
        if not self.busy:
            self.dialog_delay.stop()
            self.dialog.hide()

    def _finish(self, done, result, error):
        self.busy = False
        self.countdown.stop()
        self.bar.setEnabled(True)
        self.menuBar().setEnabled(True)
        QTimer.singleShot(0, self._hide_dialog)  # stays open if `done` starts the next step
        self.message.clear()
        if error or self.cancelled:
            self._keep_lock(self.lock)
            for path in self.partial:
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    with suppress(OSError):
                        path.unlink()
        if self.cancelled:
            self.message.setText("Cancelled.")
        elif error:
            QMessageBox.warning(self, "Gitterknecht", str(error) or type(error).__name__)
        else:
            done(result)
        if not self.busy:  # else `done` has started the next step
            self._show_scans()

    def _progress(self, percent, text):
        self.dialog.bar.setRange(0, 100)
        self.dialog.bar.setValue(percent)
        self.dialog.label.setText(text)

    # --- layers ---

    def change(self, layers):
        """Replace the layers, undoably."""
        self.history = (self.history + [self.layers])[-20:]
        self._show_layers(layers)

    def undo(self):
        if self.history:
            self._show_layers(self.history.pop())

    def _show_layers(self, layers):
        old, row = [x.id for x in self.layers], self.list.currentRow()
        rows = {x.id: i for i, x in enumerate(layers)}
        added = [i for i, x in enumerate(layers) if x.id not in old]
        if added:
            row = added[-1]
        else:
            row = rows.get(old[row] if row >= 0 else None, min(row, len(layers) - 1))
        self.layers = layers
        self.selection, self.marker_selection = {}, {}
        self.list.blockSignals(True)
        self.list.clear()
        for layer in layers:
            item = QListWidgetItem()  # `_show_usage` sets the text
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if layer.visible else Qt.CheckState.Unchecked)
            self.list.addItem(item)
        self.list.links = [(rows[p], rows[x.id], QColor.fromRgbF(*layers[rows[p]].color.tolist()))
                           for x in layers for p in x.parents if p in rows]
        self.list.setCurrentRow(row, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        self.list.blockSignals(False)
        self.draw()

    def _show_usage(self):
        """Show the RAM of each layer."""
        self.list.blockSignals(True)
        for i, layer in enumerate(self.layers):
            count = f"{len(layer.triangles):,} triangles" if layer.is_mesh else f"{len(layer.points):,} points"
            used = layer.nbytes + self.drawn.get(layer, 0)
            self.list.item(i).setText(f"{layer.name}\n{count}, {estimate.memory(used)}")
        self.list.blockSignals(False)

    def _show_total(self):
        self.layer_total.setText(f"Total RAM used: {estimate.memory(estimate.used_ram())} / "
                                 f"Size on disk: {estimate.memory(self.checkpoint_size)}")

    def _show_scans(self):
        """List the raw scans in the project folder, and update the total of the layers."""
        self.checkpoint_size = project.size(self.folder / "checkpoints") if self.folder else 0
        self._show_total()
        paths = project.find_projects(self.folder / "scans") if self.folder else []
        sizes = {p: self.scan_sizes.get(p) or project.size(p) for p in paths}  # the copies never change
        self.scan_total.setText(f"Size on disk: {estimate.memory(sum(sizes.values()))}")
        if sizes == self.scan_sizes:
            return  # keeps collapsed groups, the selection and the scroll position
        self.scan_sizes = sizes
        self.scan_tree.clear()
        for group, scans in groupby(paths, lambda p: p.parent):
            scans = list(scans)
            top = QTreeWidgetItem(self.scan_tree, [group.name, estimate.memory(sum(sizes[p] for p in scans))])
            top.setData(0, Qt.ItemDataRole.UserRole, group)
            if group == self.folder / "scans":  # lists the scans without a group, and is none itself
                top.setFlags(Qt.ItemFlag.ItemIsEnabled)
            for p in scans:
                item = QTreeWidgetItem(top, [p.name, estimate.memory(sizes[p])])
                item.setData(0, Qt.ItemDataRole.UserRole, p)
        self.scan_tree.expandAll()

    def highlighted_scans(self):
        """The folders of the scans selected in the tree, including all scans of selected groups."""
        items = self.scan_tree.selectedItems()
        items += [item.child(i) for item in items for i in range(item.childCount())]
        return sorted({item.data(0, Qt.ItemDataRole.UserRole) for item in items if not item.childCount()})

    def _scan_menu(self, pos):
        if self.busy:
            return
        self._show_scans()  # folders may have been deleted in another program; this also clears the selection then
        paths, items = self.highlighted_scans(), self.scan_tree.selectedItems()
        if not paths or not self.scan_tree.itemAt(pos):
            return
        menu = QMenu(self)
        menu.addAction("Import selected…", lambda: self._open_scans(paths))  # again, with another point spacing
        if len(items) == 1:
            path = items[0].data(0, Qt.ItemDataRole.UserRole)
            menu.addAction("Rename…", lambda: self._rename_scan(path))
        menu.addAction("Delete selected (Del)", self._delete_scans)
        menu.exec(self.scan_tree.viewport().mapToGlobal(pos))
        menu.deleteLater()

    def _all_layers(self):
        """Those of the undo history and the last save, too."""
        return {*self.layers, *self.clean, *(x for layers in self.history for x in layers)}

    def _delete_scans(self):
        """Delete the highlighted raw scans from the disk, after asking. Not undoable; layers made from them stay."""
        paths = self.highlighted_scans()
        if self.busy or not paths:
            return
        names = [f"{p.parent.name} / {p.name}" for p in paths]
        if len(names) > 15:  # else the buttons may be below the screen
            names[14:] = [f"… and {len(names) - 14} more"]
        size = estimate.memory(sum(self.scan_sizes[p] for p in paths))
        if QMessageBox.question(
                self, "Gitterknecht", f"Delete {len(paths)} raw scan(s) ({size}) from the project folder for good? This "
                "cannot be undone. Checkpoints stay.\n\n" + "\n".join(names)) != QMessageBox.StandardButton.Yes:
            return
        for layer in self._all_layers():
            if (copy := self.scans.get(layer.source)) in paths:  # else `save` would copy the original again
                object.__setattr__(layer, "source", copy)
        self.scans = {source: copy for source, copy in self.scans.items() if copy not in paths}
        self.run("Deleting raw scans…", lambda _: self.message.setText(f"Deleted {len(paths)} raw scan(s)."),
                 process.delete_scans, paths, partial=[p.with_name(f"{p.name}.part") for p in paths])

    def _rename_scan(self, old):
        """Ask for a new name for the folder of a raw scan or group. Not undoable, and saved at once."""
        name, ok = QInputDialog.getText(self, "Rename", f"New name for {old.name}:", text=old.name)
        name = name.strip()
        if not ok or name == old.name:
            return
        if not is_folder_name(name):
            QMessageBox.warning(self, "Gitterknecht", f"“{name}” cannot be used as a folder name.")
            return
        new = old.with_name(name)

        def moved(path):
            return new / path.relative_to(old) if path and path.is_relative_to(old) else path

        manifest = find_manifest(self.folder)  # None if not saved yet
        partial = self.folder / f"{MANIFEST}.part"
        try:
            if new.exists() and not new.samefile(old):  # the same if only the case differs
                raise FileExistsError(f"{new} already exists")
            if manifest:  # as last saved, except for the new name
                data = json.loads(manifest.read_text(encoding="utf-8"))
                for x in data["layers"]:
                    if x["source"]:
                        x["source"] = moved(self.folder / x["source"]).relative_to(self.folder).as_posix()
                partial.write_text(json.dumps(data, indent=1), encoding="utf-8")
            old.rename(new)
            if manifest:
                try:
                    partial.replace(manifest)
                except OSError:
                    new.rename(old)
                    raise
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Gitterknecht", f"Could not rename {old.name}: {e}")
            return
        for layer in self._all_layers():
            # In place, as the folder has moved for the undo history too, and layers are compared by identity.
            object.__setattr__(layer, "source", moved(layer.source))
        self.scans = {source: moved(copy) for source, copy in self.scans.items()}
        self.scan_sizes = {}  # lists them again, even if only the case differs
        self._show_scans()

    def _name(self, name):
        return unique(name, {x.name for x in self.layers}.__contains__)

    def _edit(self, edits):
        """Undoably remove points: {layer: new version, or None if nothing is left of it}.

        Only an edited copy that nothing was made from is changed itself. All others stay as hidden checkpoints,
        and the change goes into a new copy.
        """
        used = {p for x in self.layers for p in x.parents}
        layers, copies = [], []
        for x in self.layers:
            if x not in edits:
                layers.append(x)
            elif x.editable and x.id not in used:
                if edits[x]:
                    layers.append(edits[x])
            else:
                layers.append(replace(x, visible=False))
                if edits[x]:
                    name = self._name(re.sub(r" edited( \d+)?$", "", x.name) + " edited")
                    copies.append(replace(edits[x], name=name, id=uuid4().hex, parents=(x.id,), source=None,
                                          editable=True))
        self.change(layers + copies)

    def _add(self, layer):
        """Undoably add a layer and hide those it was made from."""
        self.change([replace(x, visible=False) if x.id in layer.parents else x for x in self.layers] + [layer])

    def _toggled(self, item):
        i = self.list.row(item)
        self.layers = list(self.layers)
        old = self.layers[i]
        self.layers[i] = replace(old, visible=item.checkState() == Qt.CheckState.Checked)
        self.selection.pop(old, None)
        self.marker_selection.pop(old, None)
        self.draw()

    def _show_checkpoint(self, row):
        """Show this layer and hide all it was made from and all made from it, directly or not.

        Like the checkboxes, this is not undoable.
        """
        if self.busy:
            return
        layers = self.layers  # parents come before their children
        before, after = set(layers[row].parents), {layers[row].id}
        for layer in reversed(layers):
            if layer.id in before:
                before.update(layer.parents)
        for layer in layers:
            if after & set(layer.parents):
                after.add(layer.id)
        self.list.item(row).setCheckState(Qt.CheckState.Checked)
        for i, layer in enumerate(layers):
            if i != row and layer.id in before | after:
                self.list.item(i).setCheckState(Qt.CheckState.Unchecked)

    def highlighted(self):
        """The layers selected in the list, from top to bottom."""
        return [x for i, x in enumerate(self.layers) if self.list.item(i).isSelected()]

    def pick_layer(self, mouse):
        """Highlight the layer at the mouse, or none if the click was next to all layers."""
        drawn = [(x, x.points if x.is_mesh else item.pos, x.triangles) for x, item in self.items.items() if item.visible()]
        drawn += [(x, x.markers[:, :3], None) for x, item in self.marker_items.items() if item.visible()]
        layer = self.view.pick(mouse, drawn)
        row = -1 if layer is None else self.layers.index(layer)  # -1 also keeps `_show_layers` from highlighting it again
        self.list.setCurrentRow(row, QItemSelectionModel.SelectionFlag.ClearAndSelect)

    def _layer_menu(self, pos):
        if self.busy or not self.list.itemAt(pos):
            return
        menu = QMenu(self)
        menu.addAction("Delete selected (Del)", self.remove)
        menu.addAction("Export selected (Ctrl+E)", self.export)
        menu.exec(self.list.viewport().mapToGlobal(pos))
        menu.deleteLater()

    def _show_kinds(self, _):
        if not self.point_action.isChecked():  # nothing hidden stays selected, as it could be deleted unnoticed
            self.selection = {}
        if not self.marker_action.isChecked():
            self.marker_selection = {}
        self.draw()

    def draw(self):
        for item in *self.items.values(), *self.marker_items.values():
            self.view.removeItem(item)
        self.items, self.marker_items, self.drawn = {}, {}, {}
        self.view.front = None
        light = np.array([0.3, -0.5, 0.81], np.float32)
        for layer in self.layers:
            if not layer.visible:
                continue
            step = 1 if layer.is_mesh else math.ceil(len(layer.points) / estimate.MAX_DRAWN)
            shade = 0.35 + 0.65 * np.abs(layer.normals[::step] @ light)
            color = np.ones((len(shade), 4), np.float32)
            color[:, :3] = layer.color * shade[:, None]
            if layer in self.selection:
                color[self.selection[layer][::step], :3] = SELECTED
            if layer.is_mesh:
                item = gl.GLMeshItem(vertexes=layer.points, faces=layer.triangles, vertexColors=color,
                                     computeNormals=False, glOptions="opaque")
                self.drawn[layer] = color.nbytes + 2 * layer.triangles.nbytes  # pyqtgraph converts them to unsigned, twice
            else:
                points = layer.points[::step]
                self.drawn[layer] = color.nbytes + (points.nbytes if step > 1 else 0)  # thinned out points are a copy
                item = Cloud(DOT * process.point_spacing(points), pos=points, color=color, size=2, glOptions="opaque")
            item.setVisible((self.mesh_action if layer.is_mesh else self.point_action).isChecked())
            self.view.addItem(item)
            self.items[layer] = item
            if len(layer.markers):
                vertices, triangles, color = marker_mesh(layer.markers)
                if layer in self.marker_selection:  # only the black disks, which come first
                    color.reshape(2, len(layer.markers), -1, 4)[0, self.marker_selection[layer], :, :3] = SELECTED
                item = gl.GLMeshItem(vertexes=vertices, faces=triangles, vertexColors=color, computeNormals=False,
                                     glOptions="opaque")
                item.setVisible(self.marker_action.isChecked())
                self.view.addItem(item)
                self.marker_items[layer] = item
        self.view.markers = [x.markers[:, :3].astype(np.float32) for x, item in self.marker_items.items() if item.visible()]
        self.draw_boxes()
        self._lock_tools()
        self._show_usage()

    def draw_boxes(self):
        for item in self.boxes.values():
            self.view.removeItem(item)
        self.boxes = {}
        for layer in self.highlighted():
            if layer in self.items and self.items[layer].visible():
                self.boxes[layer] = gl.GLLinePlotItem(pos=box_lines(layer.points), color=(*SELECTED, 1), mode="lines",
                                                      glOptions="opaque")
                self.view.addItem(self.boxes[layer])

    def _lock_tools(self):
        """Gray out the tools that can do nothing with the visible and highlighted layers.

        A selection tool that is on stays on, so that it can be used again after changing what is visible.
        """
        shown = [x for x in self.layers if x.visible]
        clouds = [x for x in shown if not x.is_mesh]
        highlighted = self.highlighted()
        single = highlighted[0] if len(highlighted) == 1 else None
        mesh = single is not None and single.visible and single.is_mesh
        points, markers = (any(m.any() for m in x.values()) for x in (self.selection, self.marker_selection))
        self.tools.setEnabled(any(item.visible() for x, item in self.items.items() if not x.is_mesh)
                              or any(item.visible() for item in self.marker_items.values()))
        for a, usable in (
                *((a, shown) for a in self.move_actions),  # without a highlighted layer, too, as a click highlights one
                (self.delete_action, points or markers), (self.keep_action, points),
                (self.align_action, len(clouds) > 1), (self.refine_action, len(clouds) > 1 and single in clouds),
                (self.merge_action, len(clouds) > 1), (self.clean_action, any(len(x.markers) for x in clouds)),
                (self.resample_action, clouds), (self.build_action, clouds),
                (self.smooth_action, mesh), (self.simplify_action, mesh), (self.export_action, highlighted)):
            a.setEnabled(bool(usable))

    def clouds(self, needed=1):
        clouds = [x for x in self.layers if x.visible and not x.is_mesh]
        if len(clouds) < needed:
            self.message.setText(f"This needs at least {needed} visible point cloud{'s' * (needed > 1)}.")
            return []
        return clouds

    # --- actions ---

    def open(self):
        self._choose_and_open("Open", False, self.projects_dir)

    def import_project(self):
        self._choose_and_open("Import", True, self.import_dir)

    def _choose_and_open(self, verb, copy, start):
        folder = QFileDialog.getExistingDirectory(
            self, f"{verb} a saved project, a scan (Project_…) or a group (Group_…)", str(start))
        if folder:
            self.open_folder(folder, copy)

    def open_folder(self, folder, copy=False):
        """Open a saved project or add scans. With `copy`, add either to this project and copy the scans at once."""
        folder = Path(folder).absolute()
        if find_manifest(folder):
            (self._import_layers if copy else self.open_project)(folder)
            return
        paths = project.find_projects(folder)
        if not paths:
            QMessageBox.warning(self, "Gitterknecht", f"No scans found in {folder}")
            return
        self._open_scans(paths, folder if copy else None)

    def _open_scans(self, paths, copy_from=None):
        self.run_thread("Estimating time and memory…", lambda samples: self.ask_spacing(paths, samples, copy_from),
                        lambda: sample_scans(paths))

    def _fill_last_menu(self):
        self.last_menu.clear()
        for folder in last_projects():  # not checked here, as a disconnected network drive would block the menu
            self.last_menu.addAction(str(folder).replace("&", "&&"), lambda _=False, f=folder: self.open_last(f))
        self.last_menu.setEnabled(not self.last_menu.isEmpty())
        self.last_menu.addSeparator()
        self.last_menu.addAction("Clear list", lambda: self._write_last(last_projects=[]))

    def open_last(self, folder):
        if find_manifest(folder):
            self.open_project(folder)
        elif QMessageBox.question(
                self, "Gitterknecht", f"There is no project in {folder}. It may have been moved or deleted, or its "
                "drive is not connected.\n\nRemove it from the list?") == QMessageBox.StandardButton.Yes:
            self._write_last(last_projects=[str(x) for x in last_projects() if x != folder])

    def _remember(self, folder):
        self.projects_dir = folder.parent
        self._write_last(last_projects=[str(folder), *(str(x) for x in last_projects() if x != folder)][:10],
                         projects_dir=str(folder.parent))

    def _remember_import(self, folder):
        self.import_dir = folder.parent
        self._write_last(import_dir=str(folder.parent))

    def _write_last(self, **values):
        file = last_projects_file()
        for key, value in values.items():
            file.setValue(key, value)
        file.sync()
        if file.status() != QSettings.Status.NoError:  # no dialog, as the project itself is fine
            self.message.setText(f"{self.message.text()} Could not update the last folders in {LAST_PROJECTS}".strip())

    def ask_spacing(self, paths, samples, copy_from=None):
        """Ask for the voxel size, then load the scans. `copy_from`: the chosen folder, if they are to be copied first."""
        dialog = QInputDialog(self)
        dialog.setWindowTitle("Point spacing")
        dialog.setInputMode(QInputDialog.InputMode.DoubleInput)
        dialog.setDoubleDecimals(2)
        dialog.setDoubleRange(0.05, 20)
        dialog.setDoubleValue(project.resolution(paths[0]))

        def show_cost(voxel):
            text = "No estimate, a scan could not be read."
            if samples:
                seconds, peak, kept = estimate.total_cost(samples, voxel)
                text = (f"Time to load: about {estimate.duration(sum(seconds))}\n"
                        f"Additional RAM: about {estimate.memory(peak)} while loading, {estimate.memory(kept)} afterwards")
            dialog.setLabelText(f"{len(paths)} scan(s) found.\n{text}\n\n"
                                "Distance between points in mm (smaller is finer and slower):")

        show_cost(dialog.doubleValue())
        dialog.doubleValueChanged.connect(show_cost)
        ok, voxel = dialog.exec(), dialog.doubleValue()
        dialog.deleteLater()
        if not ok:
            return
        if not self.folder and not self.choose_folder(paths) and copy_from:  # otherwise `save` asks again
            return
        if copy_from:
            def copied(copies):
                self._remember_import(copy_from)
                self.load_all(list(copies.values()), voxel, samples)

            self._copy_scans(paths, copied)
        else:
            self.load_all(paths, voxel, samples)

    def load_all(self, paths, voxel, samples):
        self.load(paths, voxel, estimate.total_cost(samples, voxel)[0] if samples else [])

    def _show_time_left(self):
        text, end, later = self.loading
        left = end - time.monotonic()
        self.dialog.label.setText(f"{text} about {estimate.duration(max(left, 0) + later)} left"
                                  + ", slower than expected" * (left < -3))

    def load(self, paths, voxel, seconds):
        """Load scans one by one. `seconds`: expected time for each, or empty."""
        first = not self.layers
        path, *rest = paths
        start = time.monotonic()

        def done(result):
            later = seconds[1:]
            if later:  # this computer may be faster or slower than the one the estimate was made for
                speed = min(max((time.monotonic() - start) / seconds[0], 0.5), 2)
                later = [s * speed for s in later]
            try:
                markers = with_origin(project.read_markers(path))
            except (OSError, ValueError) as e:  # the points are fine without them
                markers = np.empty((0, 10))
                self.message.setText(f"Could not read the markers: {e}")
            raw = sum(x.source is not None for x in self.layers)  # these are always at the top
            layer = Layer(self._name(f"{path.parent.name} / {path.name}"), *result, voxel, COLORS[raw % len(COLORS)],
                          source=path, markers=markers)
            self.change(self.layers[:raw] + [layer] + self.layers[raw:])
            if first:
                self.view.look_at(layer.points)
            if rest:
                self.load(rest, voxel, later)

        text = f"Loading {path.parent.name} / {path.name}…"
        self.run(text, done, process.load, path, voxel)
        if self.busy and seconds:
            self.loading = text, start + seconds[0], sum(seconds[1:])
            self._show_time_left()
            self.countdown.start()

    # --- project folder ---

    def choose_folder(self, scans=()):
        """Ask for the folder of this project. False if cancelled."""
        scans = [*scans, *(x.source for x in self.layers if x.source)]
        while folder := QFileDialog.getExistingDirectory(
                self, "Choose an empty folder for this project", str(self.projects_dir)):
            folder = Path(folder)
            if any(x.name != LOCK for x in folder.iterdir()) or any(folder.is_relative_to(scan) for scan in scans):
                QMessageBox.warning(self, "Gitterknecht", "Please choose or create an empty folder outside the "
                                    "scans, so that no other files are mixed with the project.")
            elif lock := self._lock(folder):
                self.folder, self.lock, self.projects_dir = folder, lock, folder.parent
                self._write_last(projects_dir=str(folder.parent))
                return True
        return False

    def _lock(self, folder):
        """Lock a project folder against other instances. None if it is in use."""
        lock = QLockFile(str(folder / LOCK))
        lock.setStaleLockTime(0)  # a lock does not expire, but Qt replaces one of a crashed program on this computer
        if lock.tryLock(0) or lock.error() != QLockFile.LockError.LockFailedError:
            return lock  # not locked if the folder is read-only, but then nobody can save there
        _, host, _ = lock.getLockInfo()
        if host != QSysInfo.machineHostName() and QMessageBox.question(
                self, "Gitterknecht", f"{folder} is open on {host or 'another computer'}, or was not closed properly "
                "there.\n\nDelete the lock and open it anyway? If it is still open there, whoever saves last overwrites "
                "the changes of the other.") != QMessageBox.StandardButton.Yes:
            return None
        if lock.removeStaleLockFile() and lock.tryLock(0):  # fails while a running program holds the file
            return lock
        QMessageBox.warning(self, "Gitterknecht", f"{folder} is already open in another window.")
        return None

    def _keep_lock(self, lock):
        """Release the locks except for this one, which may be None."""
        for x in self.lock, self.opening:
            if x and x is not lock:
                x.unlock()
        self.lock, self.opening = lock, None

    def _scan_folder(self, group, name, taken=()):
        """A new folder in the project for the raw data of a scan, and none of those in `taken`."""
        parent = self.folder / "scans" / group
        return parent / unique(name, lambda n: (parent / n).exists() or parent / n in taken)

    def _copy_scan(self, source, done, partial=()):
        """Copy a scan folder into the project, then done(copy)."""
        target = self._scan_folder(source.parent.name, source.name)
        self.run(f"Copying {source.parent.name} / {source.name}…", lambda _: done(target), process.copy_scan, source,
                 target, partial=[*partial, target.with_name(f"{target.name}.part")])

    def _copy_scans(self, sources, done):
        """Copy all these scan folders into the project or, if one fails, none. Then done({source: copy})."""
        sources, copies = list(sources), {}

        def next_scan():
            if len(copies) == len(sources):
                done(copies)
                return
            source = sources[len(copies)]

            def copied(target):
                copies[source] = target
                next_scan()

            self._copy_scan(source, copied, copies.values())

        next_scan()

    def _discard(self):
        """Ask before unsaved changes are lost."""
        return self.layers == self.clean or QMessageBox.question(
            self, "Gitterknecht", "There are unsaved changes. Discard them?") == QMessageBox.StandardButton.Yes

    def save(self):
        if not self.layers:
            self.message.setText("There is nothing to save.")
            return
        if not self.folder and not self.choose_folder():
            return
        layers, files, writes = self.layers, {}, []
        written_files = []
        for layer in layers:
            points, file = self.saved.get(layer.id, (None, None))
            # Edits always create new arrays, so the same array means the same content.
            if points is layer.points and (self.folder / "checkpoints" / file).exists():
                files[layer.id] = file
            else:
                writes.append(layer)
        # Missing folders are skipped, so that the rest can be saved. `_write_manifest` lists them.
        copies = [s for s in dict.fromkeys(x.source for x in layers if x.source)
                  if s not in self.scans and not s.is_relative_to(self.folder) and s.is_dir()]

        def next_step():
            if copies:
                source = copies.pop(0)

                def copied(target):
                    self.scans[source] = target
                    next_step()

                self._copy_scan(source, copied)
            elif writes:
                layer = writes.pop(0)
                # Always a new file, so that the last save stays intact until the manifest is replaced.
                file = f"{re.sub(r'[^\w-]+', '-', layer.name)[:60]}-{uuid4().hex[:8]}.ply"
                written_files.append(self.folder / "checkpoints" / file)

                def written(_):
                    files[layer.id] = file
                    next_step()

                self.run(f"Saving {layer.name}…", written, process.save_mesh if layer.is_mesh else process.save_cloud,
                         written_files[-1], layer.points, layer.triangles if layer.is_mesh else layer.normals,
                         partial=written_files)
            else:
                self._write_manifest(layers, files)

        try:
            (self.folder / "checkpoints").mkdir(parents=True, exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, "Gitterknecht", str(e))
            return
        next_step()

    def _write_manifest(self, layers, files):
        sources = {x.source: self.scans.get(x.source, x.source) for x in layers if x.source}
        missing = [s for s, copy in sources.items() if not copy.is_relative_to(self.folder)]
        sources = {s: copy.relative_to(self.folder).as_posix() for s, copy in sources.items() if s not in missing}
        entries = [{
            "id": x.id, "name": x.name, "file": files[x.id], "mesh": x.is_mesh, "voxel": x.voxel,
            "color": x.color.tolist(), "visible": x.visible, "editable": x.editable, "parents": x.parents,
            "markers": x.markers.tolist(),
            "source": sources.get(x.source),
        } for x in layers]
        partial = self.folder / f"{MANIFEST}.part"
        try:
            partial.write_text(json.dumps({"version": 1, "layers": entries}, indent=1), encoding="utf-8")
            partial.replace(self.folder / MANIFEST)
        except OSError as e:
            QMessageBox.warning(self, "Gitterknecht", str(e))
            return
        with suppress(OSError):  # ignored next to the new one
            (self.folder / OLD_MANIFEST).unlink(missing_ok=True)
        for unused in {file for _, file in self.saved.values()} - set(files.values()):
            with suppress(OSError):  # e.g. open in another program; it only wastes space
                (self.folder / "checkpoints" / unused).unlink()
        self.saved = {x.id: (x.points, files[x.id]) for x in layers}
        self.clean = layers
        self._show_scans()
        self.message.setText(f"Saved {self.folder}")
        self._remember(self.folder)
        if missing:
            QMessageBox.warning(self, "Gitterknecht", "The project was saved, but without the raw data of these scans, as "
                                "their folders no longer exist. To include it, bring them back and save again.\n\n"
                                + "\n".join(map(str, missing)))

    def open_project(self, folder):
        if not self._discard():
            return
        same = self.folder and self.folder.resolve() == folder.resolve()
        self.opening = self.lock if same else self._lock(folder)
        if not same and not self.opening:
            return

        def loaded(layers, files):
            self._keep_lock(self.opening)
            self.folder, self.scans, self.history, self.dropped = folder, {}, [], []
            self.saved = {x.id: (x.points, file) for x, file in zip(layers, files)}
            self._show_layers(layers)
            self.clean = layers
            self.view.look_at(next((x for x in layers if x.visible), layers[0]).points)
            self._remember(folder)

        self._load_layers(folder, loaded)

    def _import_layers(self, folder):
        """Undoably add the layers of another saved project. `save` writes them into this one."""
        if not self.folder and not self.choose_folder([folder]):
            return

        def loaded(layers, _):
            def copied(copies):
                first = not self.layers
                ids = {x.id: uuid4().hex for x in layers}  # the same project may be imported twice
                added = list(self.layers)
                for x in layers:
                    name = unique(x.name, {y.name for y in added}.__contains__)
                    added.append(replace(x, name=name, id=ids[x.id], source=copies.get(x.source),
                                         parents=tuple(ids[p] for p in x.parents if p in ids)))
                self.change(sorted(added, key=lambda x: x.source is None))  # raw clouds stay at the top
                self._remember_import(folder)
                if first:
                    self.view.look_at(next((x for x in layers if x.visible), layers[0]).points)

            # The raw scans are missing if they were removed to share the project.
            self._copy_scans(dict.fromkeys(x.source for x in layers if x.source and x.source.is_dir()), copied)

        self._load_layers(folder, loaded)

    def _load_layers(self, folder, done):
        """Read the layers of a saved project, then done(layers, their file names)."""
        def read_markers(rows):
            old = not rows or len(rows[0]) == 7  # saved before there were origins, or any markers
            markers = np.array(rows, np.float64).reshape(-1, 7 if old else 10)
            return with_origin(markers) if old else markers

        try:
            data = json.loads((find_manifest(folder) or folder / MANIFEST).read_text(encoding="utf-8"))
            if data["version"] != 1:
                raise ValueError("it was saved by a newer version")
            entries = [(x["file"], x["mesh"], dict(
                name=str(x["name"]), voxel=float(x["voxel"]), color=np.array(x["color"], np.float32).reshape(3),
                visible=bool(x["visible"]), id=str(x["id"]), parents=tuple(x["parents"]),
                source=folder / x["source"] if x["source"] else None, editable=bool(x["editable"]),
                markers=read_markers(x.get("markers", []))))
                for x in data["layers"]]
            # The project may come from someone else. `save` deletes files that are no longer needed, and importing
            # copies the scans.
            sources = [values["source"] for _, _, values in entries if values["source"]]
            if (not entries or not all(re.fullmatch(r"[^/\\:]+\.ply", file) for file, _, _ in entries)
                    or not all(s.is_relative_to(folder) and ".." not in s.relative_to(folder).parts for s in sources)):
                raise ValueError("it lists no checkpoints, or files outside of the project")
        except (OSError, ValueError, KeyError, TypeError) as e:
            self._keep_lock(self.lock)
            QMessageBox.warning(self, "Gitterknecht", f"Could not open {folder}: {e}")
            return
        layers = []

        def next_layer():
            file, mesh, values = entries[len(layers)]
            self.run(f"Loading {values['name']}…", loaded, process.load_checkpoint, folder / "checkpoints" / file, mesh)

        def loaded(result):
            points, normals, triangles = result
            layers.append(Layer(points=points, normals=normals, triangles=triangles, **entries[len(layers)][2]))
            if len(layers) < len(entries):
                next_layer()
            else:
                done(layers, [file for file, _, _ in entries])

        next_layer()

    def new_project(self):
        if self.close_project() and self.choose_folder():  # if cancelled, `save` asks again
            self.message.setText(f"New project in {self.folder}. Open a scan folder, or import scans from the scanner.")

    def close_project(self):
        """False if cancelled."""
        if not self._discard():
            return False
        self._keep_lock(None)
        self.folder, self.saved, self.scans, self.history, self.dropped, self.clean = None, {}, {}, [], [], []
        self._show_layers([])
        self._show_scans()
        self.message.clear()
        return True

    def _check_scanner(self):
        """Update the status in the Device menu, which shows the last one until the scanner has answered."""
        def work():
            if not self.scanner_lock.acquire(blocking=False):
                return  # the last check is still running
            try:
                from .usb import Scanner
                with Scanner() as scanner:
                    status = scanner.status()
            except Exception:  # Import… shows the reason
                status = None
            finally:
                self.scanner_lock.release()
            self.scanner_checked.emit(status)

        threading.Thread(target=work, daemon=True).start()

    def _show_scanner(self, status):
        connection, battery, storage = self.scanner_lines
        connection.setText("Connected" if status else "Disconnected")
        battery.setVisible(bool(status))
        storage.setVisible(bool(status))
        if status:
            battery.setText(f"Battery {status[0]:.0%} full")
            storage.setText(f"Storage {status[1]:.0%} used")

    def import_scans(self):
        try:
            from .usb import Scanner, ScannerError
        except ImportError as e:
            QMessageBox.warning(self, "Gitterknecht", f"USB support is not installed: {e}")
            return

        def list_projects():
            with self.scanner_lock, Scanner() as scanner:
                return scanner.projects()

        def choose(groups):
            dialog = ImportDialog(self, groups)
            if not dialog.exec() or not (chosen := dialog.chosen()):
                return
            if not self.folder and not self.choose_folder():
                return
            # Names come from the device, so use only their last part, which may still be "..".
            names = [(Path(group).name, Path(name).name, path) for group, name, path in chosen]
            for name in (x for group, scan, _ in names for x in (group, scan)):
                if not is_folder_name(name):
                    QMessageBox.warning(self, "Gitterknecht", f"“{name}” cannot be used as a folder name. Please rename "
                                        "it on the scanner.")
                    return
            paths = []
            for group, scan, _ in names:  # two can have the same name, and no folder exists yet
                paths.append(self._scan_folder(group, scan, paths))
            jobs = [(path, folder) for (_, _, path), folder in zip(names, paths)]
            trim = self.trim_import.isChecked()

            def copy():
                with self.scanner_lock, Scanner() as scanner:
                    for remote, folder in jobs:
                        start = time.monotonic()

                        def progress(done, total):
                            if self.cancelled:
                                raise ScannerError("Cancelled")
                            left = (time.monotonic() - start) * (total - done) / max(done, 1)
                            self.progressed.emit(100 * done // max(total, 1), f"Copying {folder.parent.name} / "
                                                 f"{folder.name}… about {estimate.duration(left)} left")

                        scanner.download(remote, folder, progress, trim)
                return sample_scans(paths)

            def copied(samples):
                self.load_all(paths, project.resolution(paths[0]), samples)

            self.run_thread("Copying…", copied, copy)

        self.run_thread("Reading the scanner's list…", choose, list_projects)

    def _use_move(self, scene):
        if self.tools.checkedAction():
            self.tools.checkedAction().setChecked(False)
        self._set_move(scene)

    def _set_move(self, scene):
        self.moves_scene = scene
        self._show_move()
        if scene:
            self.message.setText("Right button moves all clouds and meshes, also hidden ones, Shift + right button turns them on the screen.")
        else:
            self.message.setText("Left click highlights a cloud or mesh, right button moves it, Shift + right button turns it on the screen. "
                                 "Then Locally Align selected.")

    def _show_move(self):
        """Check the button of what the right mouse button moves, or none while a selection tool is on."""
        for scene, a in enumerate(self.move_actions):
            a.setChecked(scene == self.moves_scene and not self.tools.checkedAction())

    def _set_tool(self, _):
        self.mode = self.tools.checkedAction() or self.mode
        self._show_move()
        self.view.selecting = self.select_action.isChecked()
        self.view.brushing = self.brush_action.isChecked() or self.sphere_action.isChecked()
        self.view.outlining = self.outline_action.isChecked()
        if self.view.outlining:
            self.message.setText("Hold Shift and click the corners of an area, then release Shift to select its points. "
                                 "Ctrl instead of Shift subtracts them.")
        self.view.clear_outline()
        self.view.outline.setVisible(self.view.outlining)
        self.view.brush.hide()
        if self.view.brushing:
            self.view.brush = self.view.sphere if self.sphere_action.isChecked() else self.view.circle
            self.view.brush.show()
        # the circle and the dotted lines also follow the mouse without a button
        self.view.setMouseTracking(self.view.brushing or self.view.outlining)
        self.view.setCursor(Qt.CursorShape.CrossCursor if self.view.selecting or self.view.brushing or self.view.outlining
                            else Qt.CursorShape.ArrowCursor)

    def select(self, area, modifiers):
        subtract = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        if not subtract and not modifiers & Qt.KeyboardModifier.ShiftModifier:
            self.selection, self.marker_selection = {}, {}
        counts = []
        for items, selection, points in ((self.items, self.selection, lambda x: x.points),
                                         (self.marker_items, self.marker_selection, lambda x: x.markers[:, :3])):
            for layer, item in items.items():
                if not item.visible() or items is self.items and layer.is_mesh:
                    continue
                mask = self.view.inside(points(layer), area)
                old = selection.get(layer, False)
                selection[layer] = old & ~mask if subtract else old | mask
            counts.append(sum(int(m.sum()) for m in selection.values()))
        self.message.setText(f"{counts[0]:,} points and {counts[1]:,} markers selected")
        self.draw()

    def trim(self, keep):
        """Undoably delete the selected points, or `keep` only these. Selected markers are deleted from all layers."""
        gone = [] if keep else [x.markers[m, 7:] for x, m in self.marker_selection.items() if m.any()]
        if not gone and not any(m.any() for m in self.selection.values()):
            self.message.setText("No points are selected." if keep else "Nothing is selected.")
            return
        edits = {}
        for layer, selected in self.selection.items():
            mask = selected if keep else ~selected
            if not mask.all():
                edits[layer] = replace(layer, points=layer.points[mask],
                                       normals=layer.normals[mask]) if mask.any() else None
        if edits:
            self._edit(edits)
        if gone:
            gone, layers = np.concatenate(gone), []
            for x in self.layers:
                rest = ~(x.markers[:, None, 7:] == gone).all(2).any(1)
                layers.append(x if rest.all() else replace(x, markers=x.markers[rest]))
            (self._show_layers if edits else self.change)(layers)  # one undo step together with the points
            self.message.setText("Deleted the selected markers from all checkpoints.")

    def align(self):
        clouds = self.clouds(2)
        if not clouds:
            return
        fixed = next((x for x in self.highlighted() if x in clouds), clouds[0])
        moving = [x for x in clouds if x is not fixed]

        def label(layer):
            return f"{layer.name} ({COLOR_NAMES[np.abs(COLORS - layer.color).sum(1).argmin()]})"

        dialog = AlignDialog(self, f"Stays in place:\n{label(fixed)}\n\nMoved onto it:\n" + "\n".join(map(label, moving)))
        ok, by_markers = dialog.exec(), dialog.mode.currentIndex() == 1
        dialog.deleteLater()
        if not ok:
            return
        results = {}  # by id, as a click on a checkbox replaces the layer before the dialog blocks the window

        def next_cloud():
            layer = moving[0]
            done_clouds = [fixed, *results.values()]
            if by_markers:
                self.run(f"Aligning {layer.name}…", aligned, process.align_markers, layer.markers,
                         np.concatenate([x.markers for x in done_clouds]))
            else:
                self.run(f"Aligning {layer.name}…", aligned, process.align_to, (layer.points, layer.normals),
                         [(x.points, x.normals) for x in done_clouds], layer.voxel)

        failed = []

        def aligned(result):
            transform, match = result  # the overlap, or how many markers match
            layer = moving.pop(0)
            if match >= (MIN_MARKERS if by_markers else MIN_OVERLAP):
                results[layer.id] = transformed(layer, transform)
            else:
                failed.append(layer.name)
            if moving:
                next_cloud()
                return
            if results:
                self.change([replace(results[x.id], visible=x.visible) if x.id in results else x for x in self.layers])
            self.message.setText(f"Aligned {len(results)} cloud(s). "
                                 + (f"Last one: {match} matching markers" if by_markers else f"Last overlap: {match:.0%}"))
            if failed:
                QMessageBox.warning(self, "Gitterknecht", f"Too {'few matching markers' if by_markers else 'little overlap'}, "
                                    "not moved: " + ", ".join(failed))

        next_cloud()

    def drag_layers(self, start, end, turn):
        if self.drag is None:
            if self.busy:
                return
            if self.moves_scene:
                layers = self.layers
                shown = [x for x in layers if x.visible]
                if not shown:
                    self.message.setText("Show at least one cloud or mesh to see where they are moved.")
                    return
            else:
                layers = shown = self.highlighted()
                if len(layers) != 1 or not layers[0].visible:
                    self.message.setText("Highlight one visible cloud or mesh to move it.")
                    return
            low = np.min([x.points.min(0) for x in shown], 0)
            high = np.max([x.points.max(0) for x in shown], 0)
            self.drag = layers, self.layers, (low + high) / 2, np.eye(4)
        layers, before, center, t = self.drag
        t = self.view.drag_transform(t[:3, :3] @ center + t[:3, 3], start, end, turn) @ t
        self.drag = layers, before, center, t
        for items in self.items, self.marker_items, self.boxes:
            for layer in layers:
                if layer in items:
                    items[layer].setTransform(t)

    def drop_layers(self):
        if self.drag is None:
            return
        (layers, before, _, t), self.drag = self.drag, None
        if self.layers is not before:  # e.g. undone meanwhile
            self.draw()  # without the transform
            return
        moved = {x: transformed(x, t) for x in layers}
        result = [moved.get(x, x) for x in self.layers]
        if layers == self.dropped:  # one undo step for all drags in a row, as each step keeps a copy of the points
            self._show_layers(result)
        else:
            self.change(result)
        self.dropped = list(moved.values())

    def refine(self):
        clouds = self.clouds(2)
        if not clouds:
            return
        layers = self.highlighted()
        if len(layers) != 1 or layers[0] not in clouds:
            self.message.setText("Highlight the visible point cloud that should be fitted.")
            return
        layer = layers[0]

        def done(result):
            transform, overlap = result
            if not overlap:
                QMessageBox.warning(self, "Gitterknecht", f"{layer.name} does not touch another visible cloud. "
                                    "Place it closer with Transform selected.")
                return
            self.change([transformed(x, transform) if x.id == layer.id else x for x in self.layers])
            self.message.setText(f"Locally aligned {layer.name}. Overlap: {overlap:.0%}")

        self.run(f"Locally aligning {layer.name}…", done, process.align_to, (layer.points, layer.normals),
                 [(x.points, x.normals) for x in clouds if x is not layer], layer.voxel, False)

    def merge(self):
        clouds = self.clouds(2)
        if clouds:
            voxel = min(x.voxel for x in clouds)

            def done(result):
                self._add(Layer(self._name("Merged"), *result, voxel, clouds[0].color,
                                parents=tuple(x.id for x in clouds),
                                markers=np.concatenate([x.markers for x in clouds])))

            self.run("Merging…", done, process.merge, [(x.points, x.normals) for x in clouds], voxel)

    def remove_markers(self, ask=True, then=None):
        """Without `ask`, the suggested values are used. then(layer) continues with the new cloud."""
        clouds = self.clouds()
        if not clouds:
            return
        markers = np.concatenate([x.markers for x in clouds])
        if not len(markers):
            self.message.setText("The visible clouds have no markers.")
            return
        dialog = MarkerDialog(self)
        ok, front, back, expand = not ask or dialog.exec(), dialog.front.value(), dialog.back.value(), dialog.expand.value()
        dialog.deleteLater()
        if not ok:
            return
        voxel = min(x.voxel for x in clouds)

        def done(result):
            layer = Layer(self._name("Cleaned up"), *result, voxel, clouds[0].color,
                          parents=tuple(x.id for x in clouds), markers=markers)
            self._add(layer)
            self.marker_action.setChecked(False)  # they would cover the new surface
            self.message.setText("Cleaned up the surface under the markers.")
            if then:
                then(layer)

        self.run("Cleaning up the surface under the markers…", done, process.cut_markers, [(x.points, x.normals) for x in clouds],
                 voxel, markers, front, back, expand)

    def resample(self):
        clouds = self.clouds()
        if not clouds:
            return
        voxel = min(x.voxel for x in clouds)
        spacing, ok = QInputDialog.getDouble(
            self, "Resample visible", f"The finest visible cloud has a point spacing of {voxel:g} mm.\n"
            "Details and walls thinner than about twice the new spacing get lost.\n\nNew distance between points in mm:",
            2 * voxel, voxel, 20, 2)
        if not ok:
            return

        def done(result):
            self._add(Layer(self._name("Resampled"), *result, spacing, clouds[0].color,
                            parents=tuple(x.id for x in clouds),
                            markers=np.concatenate([x.markers for x in clouds])))
            self.message.setText(f"Resampled: {sum(len(x.points) for x in clouds):,} → {len(result[0]):,} points.")

        self.run("Resampling…", done, process.resample, [(x.points, x.normals) for x in clouds], spacing)

    def mesh(self):
        clouds = self.clouds()
        if not clouds:
            return
        dialog = MeshDialog(self)
        has_markers = any(len(x.markers) for x in clouds)
        dialog.repair.setEnabled(has_markers)
        dialog.repair.setChecked(has_markers)
        ok, holes, pieces, repair = (dialog.exec(), dialog.holes.value(), dialog.pieces.value(),
                                     dialog.repair.isChecked())
        dialog.deleteLater()
        if not ok:
            return
        if repair:
            self.remove_markers(ask=False, then=lambda layer: self._build_mesh([layer], holes, pieces))
        else:
            self._build_mesh(clouds, holes, pieces)

    def _build_mesh(self, clouds, holes, pieces):
        voxel = min(x.voxel for x in clouds)

        def done(result):
            hidden = [replace(x, visible=False) for x in self.layers]
            self.change(hidden + [Layer(self._name("Mesh"), result[0], result[2], voxel, COLORS[0], result[1],
                                        parents=tuple(x.id for x in clouds),
                                        markers=np.concatenate([x.markers for x in clouds]))])

        self.run("Creating mesh…", done, process.mesh_clouds, [(x.points, x.normals) for x in clouds], voxel, holes,
                 pieces)

    def smooth(self):
        layers = self.highlighted()
        if len(layers) != 1 or not layers[0].is_mesh or not layers[0].visible:
            self.message.setText("Highlight the visible mesh that should be smoothed.")
            return
        layer = layers[0]

        def done(result):
            self._add(Layer(self._name("Smoothed"), *result, layer.voxel, layer.color, layer.triangles,
                            parents=(layer.id,), markers=layer.markers))
            self.message.setText(f"Smoothed {layer.name}.")

        self.run(f"Smoothing {layer.name}…", done, process.smooth, layer.points, layer.triangles)

    def simplify(self):
        layers = self.highlighted()
        if len(layers) != 1 or not layers[0].is_mesh or not layers[0].visible:
            self.message.setText("Highlight the visible mesh that should be simplified.")
            return
        layer = layers[0]

        def done(result):
            vertices, triangles, normals = result
            self._add(Layer(self._name("Simplified"), vertices, normals, layer.voxel, layer.color, triangles,
                            parents=(layer.id,), markers=layer.markers))
            self.message.setText(f"Simplified {layer.name}: {len(layer.triangles):,} → {len(triangles):,} triangles.")

        self.run(f"Simplifying {layer.name}…", done, process.simplify, layer.points, layer.triangles)

    def export(self):
        """Save the highlighted layers one after the other, asking for each file. Cancelling skips the rest."""
        layers = self.highlighted()

        def next_layer():
            if not layers:
                return
            layer = layers.pop(0)
            formats = process.MESH_FORMATS if layer.is_mesh else process.CLOUD_FORMATS
            path, _ = QFileDialog.getSaveFileName(self, f"Export {layer.name}",
                                                  str(self.export_dir / layer.name.replace(" / ", "-")),
                                                  ";;".join(f"{f.upper()} (*.{f})" for f in formats))
            if not path:
                return
            if Path(path).suffix[1:].lower() not in formats:
                QMessageBox.warning(self, "Gitterknecht",
                                    "Please use one of these endings: ." + ", .".join(formats))
                return
            path = Path(path)
            temp = path.with_name(f"{path.name}.{uuid4().hex[:8]}.part")

            def saved(_):
                self.export_dir = path.parent
                self.message.setText(f"Saved {path}")
                self._write_last(export_dir=str(path.parent))
                next_layer()

            self.run(f"Saving {layer.name}…", saved, process.export, path, temp,
                     process.save_mesh if layer.is_mesh else process.save_cloud, layer.points,
                     layer.triangles if layer.is_mesh else layer.normals, partial=[temp])

        next_layer()

    def remove(self):
        """Undoably delete the highlighted layers, after asking.

        Layers made from them move to their nearest remaining parents, which are shown in place of visible ones.
        """
        layers = self.highlighted()
        if self.busy or not layers or QMessageBox.question(
                self, "Gitterknecht", "Delete from the list?\n\n" + "\n".join(x.name for x in layers)) \
                != QMessageBox.StandardButton.Yes:
            return
        gone = {x.id: x.parents for x in layers}

        def remaining(parents):
            found = (q for p in parents for q in (remaining(gone[p]) if p in gone else (p,)))
            return tuple(dict.fromkeys(found))

        shown = remaining(x.id for x in layers if x.visible)
        self.change([replace(x, visible=x.visible or x.id in shown, parents=remaining(x.parents))
                     for x in self.layers if x.id not in gone])

    def about(self):
        QMessageBox.about(self, "About Gitterknecht",
                          "Gitterknecht is a free and open-source program to postprocess scans exported from the SHINING 3D EinScan Rigil and Rigil Lite series of 3D-scanners.\n\n"
                          f"Version {__version__}\n\n"
                          "Unofficial project, not affiliated with SHINING 3D.\n\n"
                          "Copyright (c) 2026 Florian Schmickmann, MIT License.\n\n"
                          "Uses Qt and Qt for Python, Copyright (C) The Qt Company Ltd. and other contributors, and libusb, "
                          "both under the GNU LGPL, and other open source software. "
                          "About > Licenses shows all license texts and where to get the source code.")

    def closeEvent(self, ev):
        if self.busy and QMessageBox.question(self, "Gitterknecht", "Work is still in progress. Quit anyway?") \
                != QMessageBox.StandardButton.Yes or not self._discard():
            ev.ignore()
            return
        if self.busy:
            self.dialog.reject()
            end = time.monotonic() + 10  # longer than a USB timeout
            while self.busy and time.monotonic() < end:  # until `_finish` has deleted incomplete files
                QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
                time.sleep(0.01)
        self.pool.terminate_workers()
        self._keep_lock(None)
        self.dialog_delay.stop()
        self.dialog.hide()  # while visible, it would keep the program from quitting
        ev.accept()


def show_error(kind, error, trace):
    """For `sys.excepthook`, as there is no console under pythonw and in the release."""
    sys.__excepthook__(kind, error, trace)
    if show_error.open or not issubclass(kind, Exception):  # drawing the window behind the message may fail again
        return
    show_error.open = True
    box = QMessageBox(QMessageBox.Icon.Critical, "Gitterknecht", f"Unexpected error: {error or kind.__name__}",
                      parent=QApplication.activeWindow())
    box.setDetailedText("".join(traceback.format_exception(kind, error, trace)))
    box.exec()
    box.deleteLater()
    show_error.open = False


show_error.open = False


def main():
    if sys.platform == "win32" and not getattr(sys, "frozen", False):  # else the taskbar shows the icon of python.exe
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Gitterknecht")
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(str(APP_ICON)))
    sys.excepthook = show_error
    window = MainWindow()
    window.show()
    if len(sys.argv) > 1:
        window.open_folder(sys.argv[1])
    sys.exit(app.exec())
