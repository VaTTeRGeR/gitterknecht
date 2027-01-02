"""Makes the pictures of USER-MANUAL.md: screenshots of the real program with the toy locomotive, and highlights on top.

Run from the project folder: .venv\\Scripts\\python docs\\make_images.py [picture ...]
The windows stay invisible. Folder and file dialogs are drawn here, as those of Windows would show private folders.
"""
import math
import os
import sys
import tempfile
import warnings
from dataclasses import replace
from pathlib import Path
from unittest import mock

os.environ["QT_SCALE_FACTOR"] = "2"  # sharp on high-resolution screens; all sizes below are for a factor of 1
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from OpenGL import GL
from PySide6.QtCore import QLocale, QPoint, QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPolygonF, QVector3D
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialogButtonBox, QFormLayout, QInputDialog, QLineEdit, QMenu, QStyle, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget)

from gitterknecht import app, process
from utils.test_gitterknecht import run_here

OUT = ROOT / "docs/manual-assets"
DEMO = ROOT / "examples/toy-locomotive"
SPACING = 0.5  # mm
WIDTH = 800  # of most pictures
GAP = 8  # between panels
YELLOW, RED, BLUE = QColor("#ffd60a"), QColor("#e5342b"), QColor("#0067c0")  # highlights on dark and on light, buttons
CENTER = 0, 0, 28  # of the upright locomotive
SIDE, CORNER = (-90, 0), (-50, 25)  # azimuth, elevation

app.LAST_PROJECTS = Path(tempfile.mkdtemp()) / "last.ini"  # never touch the user's own file
QLocale.setDefault(QLocale.Language.English)
qt = QApplication([])
win = app.MainWindow()
win._write_last(last_projects=["C:/Scans/Toy locomotive"])  # else the menu entry is gray
win.scanner_lock.acquire()  # the Device menu must not look for a scanner
run_here(win)
view = win.view


def show(widget):
    """Show a widget invisibly, but in the colors of an active window."""
    widget.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    widget.show()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        QApplication.setActiveWindow(widget)
    qt.processEvents()


def grab(widget):
    qt.processEvents()
    return widget.grab().toImage()


# --- the locomotive after each step ---

def moved(layers, t):
    return [app.transformed(x, t) for x in layers]


def upright(layer):
    """The transform that puts the locomotive of the first scan upright on the axis cross, facing +X."""
    up = layer.markers[np.abs(layer.markers[:, 5]) > 0.85][:, 3:6].mean(0)  # those on the roof and the table
    point = layer.markers[layer.markers[:, 0].argmax(), :3]  # on the table
    for limit in 3, 1, 0.5:  # fit the plane of the table
        near = layer.points[np.abs((layer.points - point) @ up) < limit]
        point = near.mean(0)
        normal = np.linalg.svd(near - point, full_matrices=False)[2][2]
        up = normal * np.sign(normal @ up)
    side = np.cross(up, layer.markers[layer.markers[:, 3].argmax(), 3:6])  # from the marker on the front
    side /= np.linalg.norm(side)
    t = np.eye(4)
    t[:3, :3] = np.cross(side, up), side, up
    t[:3, 3] = -t[:3, :3] @ point
    return t


def trimmed(layer, t):
    """The layer without the table and everything around the locomotive, which `t` puts upright."""
    x, y, z = app.transformed(layer, t).points.T
    keep = (np.abs(x + 1.5) < 43.5) & (np.abs(y) < 22.5) & (z > 0.7) & (z < (59.3 if t is UP else 57.4))
    keep &= ~((x > 9) & (x < 16) & (z > 56))  # a floating disk
    keep &= ~((x < -42.6) & (z < 53.5))  # a loose edge of the table
    on_part = np.abs(app.transformed(layer, t).markers[:, 0]) < 50
    return replace(layer, points=layer.points[keep], normals=layer.normals[keep], markers=layer.markers[on_part])


def step(function, *args):
    """The layer that this command adds."""
    function(*args)
    return win.layers[-1]


win.load([DEMO / "Project_1", DEMO / "Project_2"], SPACING, [])
RAW = win.layers
UP = upright(RAW[0])
UP2 = UP @ process.align_markers(RAW[1].markers, RAW[0].markers)[0]
win._edit({x: trimmed(x, t) for x, t in zip(RAW, (UP, UP2))})
EDITED = win.layers[2:]
win.list.setCurrentRow(2)
with mock.patch.object(app.AlignDialog, "exec", lambda _: True):
    win.align()
win.change(moved(win.layers, UP))
ALIGNED = win.layers[2:]
with mock.patch.object(app.QInputDialog, "getDouble", lambda *_: (2 * SPACING, True)):
    RESAMPLED = step(win.resample)
win.undo()
MERGED = step(win.merge)
win.undo()
CLEANED = step(win.remove_markers, False)
win.marker_action.setChecked(True)
MESH = step(win._build_mesh, [CLEANED], 3, 1)
SMOOTH = step(win.smooth)
ALL = win.layers
SIMPLE = step(win.simplify)
STANDING = moved(RAW[:1], UP) + moved(RAW[1:], UP2)  # the raw scans, both upright; the second one was turned over


# --- screenshots ---

def camera(angles, width, center=CENTER, flat=False):
    """Look at `center` from (azimuth, elevation), so that the view is `width` mm wide there."""
    view.set_orthographic(flat)
    view.opts["center"] = QVector3D(*map(float, center))
    view.setCameraPosition(azimuth=angles[0], elevation=angles[1],
                           distance=width / 2 / math.tan(math.radians(view.opts["fov"] / 2)))


def scene(layers, highlighted=None, axes=False, markers=True, visible=None):
    """Show these layers, or only those in the rows `visible`."""
    win.layers = []  # else the row that was highlighted before stays so
    win._show_layers([replace(x, visible=visible is None or i in visible) for i, x in enumerate(layers)])
    win.marker_action.setChecked(markers)
    view.axes.setVisible(axes)
    win.list.setCurrentRow(-1 if highlighted is None else highlighted)
    win.draw_boxes()


def shot(width, height, *args, **kwargs):
    """The 3D view in this size. Arguments: see `camera`."""
    view.setFixedSize(width, height)
    if args:
        camera(*args, **kwargs)
    return grab(view)


def mark(where):
    """Select the points and markers of the first layer for which where(x, y, z) is true."""
    layer = win.layers[0]
    win.selection = {layer: where(*layer.points.T)}
    win.marker_selection = {layer: where(*layer.markers[:, :3].T)}
    win.draw()


def on_screen(point):
    x, y, _ = view.on_screen(np.float32([point]))
    return QPointF(x[0], y[0])


def paint(brush, points, radius):
    """Move the mouse with a pressed button from point to point of the widget."""
    view.brushing, view.brush = True, brush
    brush.radius, brush.stroke = radius, []
    brush.mapFromGlobal = lambda _: QPointF(*points[-1]).toPoint()  # instead of the real mouse
    brush.show()
    for a, b in zip(points, points[1:]):
        for t in np.linspace(0, 1, 12):
            brush.extend(QPointF(*a) * (1 - t) + QPointF(*b) * t)


def release(brush):
    """Select what was painted."""
    area = brush.area()
    brush.stroke = []
    brush.hide()
    view.brushing = False
    win.select(area, Qt.KeyboardModifier.NoModifier)


def dialog(call, kind, prepare=None):
    """(screenshot, title) of the dialog of this class that call() opens. It is cancelled."""
    found = []

    class Shown(kind):
        def exec(self, *_):
            if prepare:
                prepare(self)
            show(self)
            found.append((grab(self), self.windowTitle()))
            self.close()
            return 0

    with mock.patch.object(app, kind.__name__, Shown):
        call()
    show(win)
    return found[0]


def menu(name, item):
    """(menu bar up to View, open menu, area of the highlighted item in the menu)."""
    action = next(x for x in win.menuBar().actions() if x.text().replace("&", "") == name)
    popup = action.menu()
    popup.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    win.menuBar().setActiveAction(action)
    entry = next(x for x in popup.actions() if x.text().startswith(item))
    popup.setActiveAction(entry)
    end = next(win.menuBar().actionGeometry(x).right() for x in win.menuBar().actions() if "View" in x.text())
    bar = win.menuBar().grab(QRect(0, 0, end, win.menuBar().height())).toImage()
    result = bar, grab(popup), popup.actionGeometry(entry)
    popup.close()
    return result


def tool(name):
    """A screenshot of the toolbar's button with this name, not checked and not gray."""
    action = next(x for x in win.bar.actions() if x.iconText() == name)
    checked = action.isChecked()
    action.setChecked(False)
    button = win.bar.buttons[action]
    button.setEnabled(True)
    image = button.grab().toImage()
    button.setEnabled(action.isEnabled())
    action.setChecked(checked)
    return image


# --- drawing ---

class Picture:
    def __init__(self, width, height, light=False):
        self.image = QImage(2 * width, 2 * height, QImage.Format.Format_ARGB32_Premultiplied)
        self.image.setDevicePixelRatio(2)
        self.image.fill(Qt.GlobalColor.transparent)
        self.p = QPainter(self.image)
        self.p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.accent = RED if light else YELLOW
        if light:
            self.box(QRectF(0, 0, width, height), "#e4e7ec")

    def box(self, rect, fill, line=None, radius=6):
        self.p.setPen(QPen(QColor(line), 1) if line else Qt.PenStyle.NoPen)
        self.p.setBrush(QColor(fill))
        self.p.drawRoundedRect(rect, radius, radius)

    def paste(self, image, x, y, width=None, radius=6):
        """Draw a screenshot, scaled if a width is given. Returns its area."""
        size = QSize(image.size()) / image.devicePixelRatio()
        rect = QRectF(x, y, width or size.width(), size.height() * (width / size.width() if width else 1))
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        self.p.save()
        self.p.setClipPath(path)
        self.p.drawImage(rect, image)
        self.p.restore()
        return rect

    def text(self, x, y, text, size=13, color="#1b1b1b", bold=False, center=False):
        """`y` is the middle of the line. Returns the width."""
        font = QFont("Segoe UI")
        font.setPixelSize(size)
        font.setBold(bold)
        self.p.setFont(font)
        width = self.p.fontMetrics().horizontalAdvance(text)
        self.p.setPen(QColor(color))
        self.p.drawText(QRectF(x - center * width / 2, y - 15, width + 9, 30), Qt.AlignmentFlag.AlignVCenter, text)
        return width

    def label(self, x, y, text, number=None):
        """A dark label with its top left corner at x, y."""
        font = QFont("Segoe UI")
        font.setPixelSize(13)
        self.p.setFont(font)
        left = 24 * (number is not None)
        self.box(QRectF(x, y, self.p.fontMetrics().horizontalAdvance(text) + 16 + left, 24), "#d9000000", radius=12)
        if number is not None:
            self.number(x + 12, y + 12, number, 10)
        self.text(x + 8 + left, y + 11.5, text, color="white")

    def number(self, x, y, number, radius=13):
        self.p.setPen(Qt.PenStyle.NoPen)
        self.p.setBrush(self.accent)
        self.p.drawEllipse(QPointF(x, y), radius, radius)
        self.text(x, y - 0.5, str(number), radius + 3, "white" if self.accent == RED else "black", True, True)

    def outlined(self, path, width=3):
        """Draw lines that are visible on any background."""
        self.p.setBrush(Qt.BrushStyle.NoBrush)
        for color, extra in ("#a0000000" if self.accent == YELLOW else "#c0ffffff", 2.5), (self.accent, 0):
            self.p.setPen(QPen(QColor(color), width + extra, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                               Qt.PenJoinStyle.RoundJoin))
            self.p.drawPath(path)

    def arrow(self, *points, both=False):
        """From the first to the last of 2 points, or of 3 points in a curve."""
        points = [QPointF(*x) if isinstance(x, tuple) else x for x in points]
        path = QPainterPath(points[0])
        if len(points) == 3:
            path.quadTo(points[1], points[2])
        else:
            path.lineTo(points[1])
        for tip, before in [(points[-1], points[-2])] + [(points[0], points[1])] * both:
            back = before - tip
            back *= 10 / math.hypot(back.x(), back.y())
            for side in QPointF(-back.y(), back.x()), QPointF(back.y(), -back.x()):
                path.moveTo(tip + back + 0.7 * side)
                path.lineTo(tip)
        self.outlined(path)

    def ring(self, center, rx, ry=None):
        path = QPainterPath()
        path.addEllipse(QPointF(*center) if isinstance(center, tuple) else center, rx, ry or rx)
        self.outlined(path, 2.5)

    def frame(self, rect, radius=5):
        path = QPainterPath()
        path.addRoundedRect(QRectF(rect), radius, radius)
        self.outlined(path, 2.5)

    def cursor(self, x, y):
        shape = [(0, 0), (0, 17), (4, 13.2), (6.6, 19.2), (9.2, 18.1), (6.7, 12.2), (12, 12.2)]
        self.p.setPen(QPen(QColor("black"), 1.2))
        self.p.setBrush(QColor("white"))
        self.p.drawPolygon(QPolygonF([QPointF(x + a, y + b) for a, b in shape]))

    def mouse(self, x, y, button, size=1):
        """A mouse with a highlighted button (left, middle or right); x, y is its center."""
        p = self.p
        p.save()
        p.translate(x, y)
        p.scale(size, size)
        body = QPainterPath()
        body.addRoundedRect(QRectF(-14, -21, 28, 42), 14, 14)
        p.setPen(Qt.PenStyle.NoPen)
        p.fillPath(body, QColor("#f2f3f5"))
        if button != "middle":
            half = QPainterPath()
            half.addRect(QRectF(-14 if button == "left" else 0, -21, 14, 18))
            p.fillPath(body & half, self.accent)
        p.setPen(QPen(QColor("#30343c"), 1.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(body)
        p.drawLine(QPointF(-14, -3), QPointF(14, -3))
        p.drawLine(QPointF(0, -21), QPointF(0, -3))
        p.setBrush(self.accent if button == "middle" else QColor("#8a8f98"))
        p.drawRoundedRect(QRectF(-3, -16, 6, 10), 3, 3)
        p.restore()

    def key(self, x, y, text):
        """A key with its left edge at x and its middle at y. Returns the width."""
        font = QFont("Segoe UI")
        font.setPixelSize(13)
        self.p.setFont(font)
        width = self.p.fontMetrics().horizontalAdvance(text) + 14
        self.box(QRectF(x, y - 12, width, 25), "#9aa0aa")
        self.box(QRectF(x, y - 12, width, 22), "#f7f8fa", "#6b7078", 5)
        self.text(x + 7, y - 1.5, text)
        return width

    def hint(self, right, bottom, button=None, *keys):
        """Keys and mouse button to press, with the bottom right corner at this place."""
        x = right - 8
        if button:
            self.box(QRectF(x - 32, bottom - 48, 40, 48), "#b0000000", radius=8)
            self.mouse(x - 12, bottom - 24, button, 0.9)
            x -= 40
        for key in reversed(keys):
            font = QFont("Segoe UI")
            font.setPixelSize(13)
            self.p.setFont(font)
            x -= self.p.fontMetrics().horizontalAdvance(key) + 14
            self.key(x, bottom - 18, key)
            x -= 6

    def window(self, image, title, x, y):
        """A screenshot with the frame that Windows draws around it. Returns the area of the screenshot."""
        size = QSize(image.size()) / image.devicePixelRatio()
        w, h = size.width(), size.height()
        for i in range(6):
            self.box(QRectF(x - i, y - i + 3, w + 2 * i, h + 30 + 2 * i), "#08000000", radius=6)
        self.p.fillRect(QRectF(x - 1, y - 1, w + 2, h + 32), QColor("#70757d"))
        self.p.fillRect(QRectF(x, y, w, 30), QColor("white"))
        self.text(x + 10, y + 14.5, title, 12)
        self.p.setPen(QPen(QColor("#1b1b1b"), 1))
        for a in 1, -1:
            self.p.drawLine(QPointF(x + w - 21, y + 15 - 5 * a), QPointF(x + w - 11, y + 15 + 5 * a))
        return self.paste(image, x, y + 30, radius=0)

    def toolbar(self, name, width=WIDTH):
        """This button of the toolbar and its name, at the top of the picture."""
        self.box(QRectF(0, 0, width, BAR - GAP), "#f0f0f0")
        area = self.paste(tool(name), 6, 4)
        accent, self.accent = self.accent, RED
        self.frame(area)
        self.cursor(area.right() - 9, area.center().y() + 5)
        self.accent = accent
        self.text(area.right() + 16, area.center().y(), name, 15, bold=True)
        return BAR

    def save(self, name):
        self.p.end()
        assert self.image.save(str(OUT / f"{name}.webp"), quality=90)


def pair(name, button, texts, images, highlight=None):
    """The usual picture: the button, and the scene before and after."""
    first, second = images
    height = first.height() // 2
    picture = Picture(WIDTH, BAR + height)
    y = picture.toolbar(button)
    for i, (image, text) in enumerate(zip(images, texts)):
        picture.paste(image, i * (HALF + GAP), y)
        picture.label(i * (HALF + GAP) + 10, y + 10, text)
    if highlight:
        highlight(picture, y)
    middle = HALF + GAP / 2
    picture.arrow((middle - 22, y + height / 2), (middle + 22, y + height / 2))
    picture.save(name)


HALF, THIRD = (WIDTH - GAP) // 2, (WIDTH - 2 * GAP) // 3
win.resize(1900, 900)
show(win)
win.bar.hide()  # most pictures show only a small 3D view
win.list.setFocus()  # else the highlighted row is gray
DOCK = win.list.parentWidget().parentWidget()
win.resizeDocks([DOCK], [305], Qt.Orientation.Horizontal)
qt.processEvents()
BAR = 48 + GAP  # height of `Picture.toolbar`


def panels(name, button, texts, images, highlight=None):
    """The button, and a row of numbered steps. highlight(picture, left edges, y) draws on top."""
    width = (WIDTH + GAP) // len(images) - GAP
    height = images[0].height() // 2
    picture = Picture(WIDTH, BAR + height)
    y = picture.toolbar(button)
    left = [i * (width + GAP) for i in range(len(images))]
    for i, (x, image, text) in enumerate(zip(left, images, texts), 1):
        picture.paste(image, x, y)
        picture.label(x + 8, y + 8, text, i)
    for x in left[1:]:
        picture.arrow((x - GAP / 2 - 13, y + height / 2), (x - GAP / 2 + 13, y + height / 2))
    if highlight:
        highlight(picture, left, y)
    picture.save(name)


def ghost(before, after):
    """`after`, with a dim image of `before`."""
    dim = before.copy()
    p = QPainter(dim)
    p.fillRect(dim.rect(), QColor(0, 0, 0, 130))
    p.end()
    result = after.copy()
    p = QPainter(result)
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Lighten)
    p.drawImage(0, 0, dim)
    p.end()
    return result


def drag(layer, start, end, turn=False):
    """The layer after dragging it with the right button from start to end."""
    center = (layer.points.min(0) + layer.points.max(0)) / 2
    return app.transformed(layer, view.drag_transform(center, QPointF(*start), QPointF(*end), turn))


def folder_dialog(width, height, folders, chosen=None):
    """A stand-in for the dialog of Windows. `folders` is a list of (depth, name)."""
    widget, tree, parents = QWidget(), QTreeWidget(), {}
    tree.setHeaderHidden(True)
    icon = qt.style().standardIcon(QStyle.StandardPixmap.SP_DirIcon)
    for depth, name in folders:
        item = QTreeWidgetItem(parents.get(depth - 1, tree), [name])
        item.setIcon(0, icon)
        parents[depth] = item
        if name == chosen:
            tree.setCurrentItem(item)
    tree.expandAll()
    form = QFormLayout()
    form.addRow("Folder:", QLineEdit(chosen or "Toy locomotive"))
    return file_dialog(widget, width, height, "Select Folder", form, tree)


def file_dialog(widget, width, height, button, form, *above):
    layout = QVBoxLayout(widget)
    for x in above:
        layout.addWidget(x, 1)
    layout.addLayout(form)
    buttons = QDialogButtonBox()
    buttons.addButton(button, QDialogButtonBox.ButtonRole.AcceptRole).setDefault(True)
    buttons.addButton("Cancel", QDialogButtonBox.ButtonRole.RejectRole)
    layout.addWidget(buttons)
    widget.resize(width, height)
    show(widget)
    if above:
        above[0].setFocus()
    image = grab(widget)
    widget.close()
    show(win)
    return image


# --- the pictures, in the order of the manual ---

PICTURES = {}


def picture(function):
    PICTURES[function.__name__.replace("_", "-")] = function


OVERVIEW = (35, 30), 290, (-5, 0, 315)  # both scans as they were loaded


@picture
def workflow():
    w, h = THIRD, 190
    images = []
    scene(RAW)
    images.append(shot(w, h, *OVERVIEW))
    scene(STANDING[:1])
    mark(lambda x, y, z: (z < 0.7) | (x > 45))
    images.append(shot(w, h, CORNER, 190))
    for layers, markers in (ALIGNED, True), ([CLEANED], False), ([MESH], False), ([SMOOTH], False):
        scene(layers, markers=markers)
        images.append(shot(w, h, CORNER, 160))
    pic = Picture(WIDTH, 2 * h + GAP)
    for i, (image, text) in enumerate(zip(images, ("Import", "Trim", "Align", "Clean up", "Mesh", "Export"))):
        x, y = i % 3 * (w + GAP), i // 3 * (h + GAP)
        pic.paste(image, x, y)
        pic.label(x + 8, y + 8, text, i + 1)
        if i % 3:
            pic.arrow((x - GAP / 2 - 13, y + h / 2), (x - GAP / 2 + 13, y + h / 2))
    x, y = 2 * (w + GAP) + w - 52, 2 * h + GAP - 60
    page = QPolygonF([QPointF(x + a, y + b) for a, b in ((0, 0), (28, 0), (42, 14), (42, 50), (0, 50))])
    pic.p.setPen(QPen(QColor("#30343c"), 1.5))
    pic.p.setBrush(QColor("#f7f8fa"))
    pic.p.drawPolygon(page)
    pic.p.drawPolyline(QPolygonF([QPointF(x + 28, y), QPointF(x + 28, y + 14), QPointF(x + 42, y + 14)]))
    pic.text(x + 21, y + 32, ".stl", 14, bold=True, center=True)
    pic.save("workflow")


@picture
def import_usb():
    win._show_scanner((0.8, 0.35))
    bar, popup, entry = menu("Device", "Import…")
    win._show_scanner(None)
    scans = {"toy-locomotive": [("Project_1", "2026-12-30 14:05", 48), ("Project_2", "2026-12-30 14:12", 46)],
             "Group_1": [("Project_1", "2026-12-28 10:20", 190)]}
    groups = {group: [{"Name": n, "DateTime": d, "Size": s * 1e6, "Path": ""} for n, d, s in rows]
              for group, rows in scans.items()}

    def tick(d):
        d.resize(430, 270)
        d.tree.topLevelItem(0).setCheckState(0, Qt.CheckState.Checked)

    image, title = dialog(lambda: app.ImportDialog(win, groups).exec(), app.ImportDialog, tick)
    pic = Picture(WIDTH, 350, light=True)
    pic.paste(bar, 16, 16, radius=0)
    x = 16 + next(win.menuBar().actionGeometry(a).x() for a in win.menuBar().actions() if "Device" in a.text())
    pic.paste(popup, x, 16 + win.menuBar().height(), radius=0)
    area = pic.window(image, title, 350, 24)
    button = QRectF(entry).translated(x, 16 + win.menuBar().height())
    pic.frame(button)
    pic.cursor(button.right() - 26, button.center().y() + 1)
    pic.arrow((button.right() + 8, button.center().y()), (area.x() - 10, button.center().y()))
    pic.frame(QRectF(area.x() + 13, area.y() + 34, area.width() - 26, 58))
    pic.save("import-usb")


@picture
def import_folder():
    image = folder_dialog(430, 270, [(0, "Scans"), (1, "toy-locomotive"), (2, "Project_1"), (2, "Project_2"),
                                     (1, "Group_1"), (2, "Project_1")], "toy-locomotive")
    pic = Picture(WIDTH, 336, light=True)
    area = pic.window(image, "Open a saved project, a scan (Project_…) or a group (Group_…)", 16, 16)
    for i, (layers, text) in enumerate(((RAW, "Group: loads all its scans"), (RAW[1:], "Project: loads only this scan"))):
        scene(layers)
        y = 16 + i * 156
        pic.paste(shot(296, 148, OVERVIEW[0], 380, OVERVIEW[2]), 488, y)
        pic.label(496, y + 8, text)
        row = area.y() + (42 if not i else 82)
        left = area.x() + (168 if not i else 158)
        pic.arrow((left, row), (left + 150, row), (482, y + 74))
    pic.save("import-folder")


@picture
def point_spacing():
    paths = [DEMO / "Project_1", DEMO / "Project_2"]
    image, title = dialog(lambda: win.ask_spacing(paths, app.sample_scans(paths)), QInputDialog)
    size = image.size() / 2
    pic = Picture(WIDTH, size.height() + 30 + 32 + GAP + 200)
    top = size.height() + 62
    pic.box(QRectF(0, 0, WIDTH, top), "#e4e7ec")
    pic.window(image, title, (WIDTH - size.width()) / 2, 16)
    for i, spacing in enumerate((0.5, 1, 2)):
        points, normals = process.load(paths[0], spacing)
        scene([app.transformed(replace(RAW[0], points=points, normals=normals), UP)], markers=False)
        pic.paste(shot(THIRD, 200, CORNER, 95, (5, 0, 32)), i * (THIRD + GAP), top + GAP)
        pic.label(i * (THIRD + GAP) + 8, top + GAP + 8, f"{spacing} mm: {len(points):,} points")
    pic.save("point-spacing")


@picture
def save_project():
    scene(RAW)
    bar, popup, entry = menu("File", "Save")
    image = folder_dialog(400, 230, [])
    pic = Picture(WIDTH, 310, light=True)
    pic.paste(bar, 16, 16, radius=0)
    pic.paste(popup, 16, 16 + win.menuBar().height(), radius=0)
    area = pic.window(image, "Choose an empty folder for this project", 380, 26)
    pic.text(area.center().x(), area.y() + 78, "This folder is empty.", 12, "#6d6d6d", center=True)
    button = QRectF(entry).translated(16, 16 + win.menuBar().height())
    pic.frame(button)
    pic.cursor(button.right() - 26, button.center().y() + 1)
    pic.arrow((button.right() + 8, button.center().y()), (area.x() - 10, button.center().y()))
    pic.save("save-project")


@picture
def window():
    view.setMinimumSize(0, 0)
    view.setMaximumSize(16777215, 16777215)
    win.resize(1100, 700)
    qt.processEvents()
    scene(ALL, len(ALL) - 1, axes=True, markers=False, visible=[len(ALL) - 1])
    camera(CORNER, 165)
    win.folder = Path(tempfile.mkdtemp())
    win.save()  # lists the raw scans
    win.message.setText("Smoothed Mesh.")
    win.bar.show()
    image = grab(win)
    win.bar.hide()
    pic = Picture(1120, 750)
    pic.accent = RED
    area = pic.window(image, "Gitterknecht", 10, 8)
    corner = area.topLeft() + view.mapTo(win, QPoint()).toPointF()
    for i, (x, y) in enumerate(((400, area.y() + 11), (corner.x() + 12 + win.bar.width() + 16, corner.y() + win.bar.y() + 12), (corner.x() - 28, area.y() + 34),
                                (corner.x() - 28, area.y() + DOCK.y() + 11), (area.right() - 28, corner.y() + 28), (200, area.bottom() - 11)), 1):
        pic.number(x, y, i, 13 if i == 5 else 10)
    pic.save("window")
    win.resize(1900, 900)
    qt.processEvents()


@picture
def toolbar():
    names = [x.iconText() for x in win.bar.actions()]
    pic = Picture(WIDTH, 16 + 6 * 46, light=True)
    for i, column in enumerate((names[:6], names[6:11], names[11:])):
        for j, name in enumerate(column):
            area = pic.paste(tool(name), 16 + i * 262, 11 + j * 46)
            pic.text(area.right() + 10, area.center().y(), name, 14)
    pic.save("toolbar")


@picture
def mouse():
    w = (WIDTH - 3 * GAP) // 4
    pic = Picture(WIDTH, 300)
    scene([SMOOTH], markers=False)
    start = shot(w, 170, CORNER, 150)
    images = [ghost(start, shot(w, 170, (-15, 25), 150)), ghost(start, shot(w, 170, CORNER, 150, (-18, -16, 28))),
              ghost(start, shot(w, 170, CORNER, 100))]
    scene(ALIGNED, 1)
    camera(CORNER, 190)
    start = shot(w, 170)
    scene([ALIGNED[0], drag(ALIGNED[1], (60, 90), (100, 55))], 1)
    images.append(ghost(start, shot(w, 170)))
    texts = (("left", "Rotate", "left button", "while selecting: right button"), ("middle", "Pan", "middle button", ""),
             ("middle", "Zoom", "wheel", ""), ("right", "Move selected or scene", "right button", "not while selecting"))
    for i, (image, (button, title, how, note)) in enumerate(zip(images, texts)):
        x = i * (w + GAP)
        pic.box(QRectF(x, 0, w, 300), "#2b2f36")
        pic.paste(image, x, 0)
        pic.mouse(x + w / 2, 202, button)
        pic.text(x + w / 2, 240, title, 15, "white", True, True)
        pic.text(x + w / 2, 261, how, 13, "#d5d9e0", center=True)
        pic.text(x + w / 2, 281, note, 12, "#aab0ba", center=True)
    pic.arrow((50, 128), (100, 165), (150, 128), both=True)
    x = w + GAP
    pic.arrow((x + 65, 130), (x + 125, 150), both=True)
    x += w + GAP
    pic.arrow((x + w / 2 + 34, 220), (x + w / 2 + 34, 186), both=True)
    x += w + GAP
    pic.arrow((x + 70, 145), (x + 112, 108))
    pic.save("mouse")


@picture
def depth_colors():
    scene(STANDING[:1], markers=False)
    args = HALF, 300, (-90, 90), 58, (-26, 0, 58)
    pic = Picture(WIDTH, 300)
    pic.paste(shot(*args, flat=True), 0, 0)
    view.set_depth_colors(True)
    pic.paste(shot(*args, flat=True), HALF + GAP, 0)
    view.set_depth_colors(False)
    for x in 0, HALF + GAP:
        pic.ring(on_screen((-25.5, 0, 61)) + QPointF(x, 0), 30)  # floats about 3 mm above the roof
    pic.label(10, 10, "Normal")
    pic.label(HALF + GAP + 10, 10, "Depth colors (D)")
    pic.save("depth-colors")


@picture
def layers():
    scene(ALL, 5, visible=[6])
    image = DOCK.grab(QRect(0, 0, DOCK.width(), 270)).toImage()
    pic = Picture(WIDTH, 302, light=True)
    area = pic.paste(image, 225, 16, radius=0)
    top = area.y() + win.list.mapTo(DOCK, QPoint()).y() + 1

    def row(i):
        return top + win.list.visualItemRect(win.list.item(i)).center().y()

    box = QPointF(area.x() + 46, row(6))
    pic.ring(box, 9)
    for y, end, left, title, *lines in (
            (110, (area.x() + 8, 110), True, "Arrow", "from a checkpoint to the one", "that was made from it"),
            (row(6) - 22, box - QPointF(14, 0), True, "Ticked checkbox", "visible: shown in", "the 3D view"),
            (row(5) - 20, (area.right() + 5, row(5)), False, "Blue row", "highlighted: click the name,", "Ctrl + click for more")):
        x = 24 if left else area.right() + 62
        pic.arrow((x + 142 if left else x - 8, end[1] if isinstance(end, tuple) else end.y()), end)
        pic.text(x, y - 2, title, 15, bold=True)
        for i, line in enumerate(lines):
            pic.text(x, y + 18 + 18 * i, line, 13, "#444")
    pic.save("layers")


SELECT = THIRD, 210


@picture
def select_rectangle():
    scene(STANDING[:1])
    camera(SIDE, 175, flat=True)
    shot(*SELECT)
    a, b = on_screen((-82, 0, 1.3)).toPoint(), on_screen((84, 0, -9)).toPoint()
    view.band.setGeometry(QRect(a, b))
    view.band.show()
    images = [shot(*SELECT)]
    view.band.hide()
    win.select(QRect(a, b), Qt.KeyboardModifier.NoModifier)
    images.append(shot(*SELECT))
    win.trim(False)
    win.list.setCurrentRow(-1)
    images.append(shot(*SELECT))

    def highlight(pic, left, y):
        pic.cursor(left[0] + b.x(), y + b.y())
        pic.hint(left[0] + THIRD - 6, y + 60, "left")
        pic.hint(left[2] + THIRD - 6, y + 48, None, "Del")

    panels("select-rectangle", "Rectangle select", ("Drag", "Selected", "Deleted"), images, highlight)


def without_table():
    layer = STANDING[0]
    keep = layer.points[:, 2] > 0.7
    return replace(layer, points=layer.points[keep], normals=layer.normals[keep], markers=ALIGNED[0].markers)


@picture
def select_circle():
    scene([without_table()])
    camera((-60, 20), 150, (22, 0, 26))
    shot(*SELECT)
    points = [(p.x(), p.y()) for p in (
        on_screen((55, -21, 11)), on_screen((61, -21, 9)), on_screen((61, -21, 1)), on_screen((54, -21, 0)))]
    paint(view.circle, points, 15)
    images = [shot(*SELECT)]
    release(view.circle)
    images.append(shot(*SELECT))
    win.trim(False)
    win.list.setCurrentRow(-1)
    images.append(shot(*SELECT))

    def highlight(pic, left, y):
        pic.hint(left[0] + THIRD - 6, y + 60, "left")
        pic.hint(left[2] + THIRD - 6, y + 48, None, "Del")

    panels("select-circle", "Circle select", ("Paint", "Selected", "Deleted"), images, highlight)


@picture
def select_sphere():
    h = 215
    pic = Picture(WIDTH, BAR + 2 * h + GAP)
    y = pic.toolbar("Sphere select")
    for row, (brush, name) in enumerate(((view.circle, "Circle"), (view.sphere, "Sphere"))):
        scene(ALIGNED, markers=False)
        shot(HALF, h, SIDE, 130)
        points = [(p.x(), p.y()) for p in (on_screen((-2, -16, 32)), on_screen((24, -16, 32)))]
        paint(brush, points, 20)
        front = shot(HALF, h)
        release(brush)
        back = shot(HALF, h, (60, 20), 140)
        top = y + row * (h + GAP)
        pic.paste(front, 0, top)
        pic.paste(back, HALF + GAP, top)
        pic.label(10, top + 10, f"{name}: paint on this side")
        pic.label(HALF + GAP + 10, top + 10, "Other side: also selected" if not row else "Other side: not selected")
        pic.ring(on_screen((11, 16, 32)) + QPointF(HALF + GAP, top), 72, 42)
        pic.arrow((HALF + GAP / 2 - 22, top + h / 2), (HALF + GAP / 2 + 22, top + h / 2))
    pic.save("select-sphere")


@picture
def select_area():
    turned = np.diag([1.0, -1, -1, 1])
    turned[2, 3] = 58
    scene(moved(STANDING[1:], turned))
    camera(SIDE, 165, flat=True)
    shot(*SELECT)
    corners = [on_screen((x, 0, z)) for x, z in ((-43.6, 1), (36, 1), (43, 28), (43, 62), (-43.6, 62))]
    view.outlining, view.outline.stroke = True, corners
    view.outline.mapFromGlobal = lambda _: corners[-1].toPoint()
    view.outline.show()
    images = [shot(*SELECT)]
    area = view.outline.area()
    view.clear_outline()
    view.outline.hide()
    view.outlining = False
    win.select(area, Qt.KeyboardModifier.NoModifier)
    images.append(shot(*SELECT))
    win.trim(True)
    win.list.setCurrentRow(-1)
    images.append(shot(*SELECT))

    def highlight(pic, left, y):
        for corner in corners:
            pic.ring(corner + QPointF(left[0], y), 6)
        pic.cursor(left[0] + corners[-1].x(), y + corners[-1].y())
        pic.hint(left[0] + THIRD - 6, y + 204, "left", "Shift")
        pic.hint(left[2] + THIRD - 6, y + 48, None, "Shift", "Del")

    panels("select-area", "Area select", ("Click corners", "Release Shift", "Kept"), images, highlight)


@picture
def trim():
    images = []
    for keep in False, True:
        scene(STANDING[:1], markers=False)
        camera(CORNER, 175)
        mark(lambda x, y, z: (z < 0.7) | (x > 45))
        if not keep:
            images.append(shot(THIRD, 210))
        win.trim(keep)
        win.list.setCurrentRow(-1)
        images.append(shot(THIRD, 210))
    pic = Picture(WIDTH, BAR + 210)
    y = pic.toolbar("Delete selected")
    for i, (image, text) in enumerate(zip(images, ("Selected", "Delete selected", "Keep selected"))):
        pic.paste(image, i * (THIRD + GAP), y)
        pic.label(i * (THIRD + GAP) + 8, y + 8, text)
        if i:
            pic.hint((i + 1) * (THIRD + GAP) - GAP - 6, y + 204, None, *(("Del",), ("Shift", "Del"))[i - 1])
    pic.save("trim")


@picture
def align():
    scene(EDITED, 0)
    image, title = dialog(win.align, app.AlignDialog)
    size = image.size() / 2
    side, h = (WIDTH - size.width() - 2 * GAP - 24) // 2, 270
    scene(EDITED, 0)
    points = np.concatenate([x.points for x in EDITED])
    before = shot(side, h, OVERVIEW[0], 265, (points.min(0) + points.max(0)) / 2)
    scene(moved(ALIGNED, np.linalg.inv(UP)))
    after = shot(side, h, OVERVIEW[0], 125, EDITED[0].points.mean(0))
    pic = Picture(WIDTH, BAR + h)
    y = pic.toolbar("Align visible to selected")
    right = WIDTH - side
    pic.box(QRectF(side + GAP, y, right - side - 2 * GAP, h), "#e4e7ec")
    pic.paste(before, 0, y)
    pic.paste(after, right, y)
    pic.label(8, y + 8, "Before")
    pic.label(right + 8, y + 8, "After")
    area = pic.window(image, title, side + GAP + 12, y + (h - size.height() - 30) / 2)
    pic.arrow((side - 14, y + 30), (side + 20, y + 30))
    pic.arrow((right - 20, y + 30), (right + 4, y + 30))
    pic.accent = RED
    pic.frame(QRectF(area.x() + 6, area.bottom() - 64, size.width() - 12, 26))
    pic.save("align")


@picture
def move():
    fixed = ALIGNED[0]
    size = THIRD, 230
    camera((-75, 15), 215, (12, 0, 38))
    view.setFixedSize(*size)
    qt.processEvents()
    rough = np.eye(4)
    rough[:3, 3] = 2, 0, 2
    last = drag(app.transformed(ALIGNED[1], rough), (130, 60), (126, 60), True)
    center = on_screen((last.points.min(0) + last.points.max(0)) / 2)
    arm = 62
    start, end = (QPointF(center.x() + arm * math.cos(a), center.y() - arm * math.sin(a)) for a in (1.0, 0.1))
    turned = drag(last, (end.x(), end.y()), (start.x(), start.y()), True)
    first = drag(turned, (0, 0), (75, -62))
    images = []
    for layer in first, turned, last:
        scene([fixed, layer], 1)
        images.append(shot(*size))
    images = [ghost(images[0], images[1]), ghost(images[1], images[2]), images[2]]

    def highlight(pic, left, y):
        c = center + QPointF(0, y)
        pic.arrow(c + QPointF(75, -62), c)
        pic.cursor(c.x(), c.y())
        pic.hint(left[0] + THIRD - 6, y + 224, "right")
        middle = QPointF(center.x() + 1.25 * arm * math.cos(0.55), center.y() - 1.25 * arm * math.sin(0.55))
        shift = QPointF(left[1], y)
        pic.arrow(start + shift, middle + shift, end + shift)
        pic.hint(left[1] + THIRD - 6, y + 224, "right", "Shift")

    panels("move", "Transform selected", ("Move", "Turn", "Close enough"), images, highlight)


@picture
def refine():
    t = np.eye(4)
    a = 0.07
    t[:3, :3] = [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
    t[:3, 3] = 3, -1, 2
    args = HALF, 270, (-60, 20), 125
    scene([ALIGNED[0], app.transformed(ALIGNED[1], t)], 1)
    before = shot(*args)
    scene(ALIGNED, 1)
    pair("refine", "Locally Align selected", ("Placed by hand", "Locally aligned"), (before, shot(*args)))


@picture
def merge():
    args = HALF, 270, CORNER, 135
    scene(ALIGNED)
    before = shot(*args)
    scene([MERGED])
    pair("merge", "Merge visible", ("Two clouds", "One cloud"), (before, shot(*args)))


@picture
def remove_markers():
    images = []
    for layer, markers in (MERGED, True), (MERGED, False), (CLEANED, False):
        scene([layer], markers=markers)
        images.append(shot(THIRD, 230, (-80, 20), 38, (20, -16, 32)))

    def highlight(pic, left, y):
        for marker in MERGED.markers:
            if np.abs(marker[:3] - (22.5, -16, 32)).max() < 2:
                at = on_screen(marker[:3])
        for x in left[1:]:
            pic.ring(at + QPointF(x, y), 46)

    panels("remove-markers", "Clean-up Surface under Markers", ("Marker", "Uneven surface under it", "Cleaned up"), images, highlight)


@picture
def resample():
    images = []
    with mock.patch.object(app, "DOT", 0.7):  # small enough to see the single points
        for layer in MERGED, RESAMPLED:
            scene([layer], markers=False)
            images.append(shot(HALF, 270, CORNER, 48, (18, 0, 42)))
    pair("resample", "Resample visible", [f"{s:g} mm: {len(x.points):,} points" for s, x in
                                          ((SPACING, MERGED), (2 * SPACING, RESAMPLED))], images)


@picture
def build_mesh():
    scene([CLEANED], markers=False)
    args = HALF, 270, CORNER, 135
    before = shot(*args)
    scene([MESH], markers=False)
    after = shot(*args)
    scene([MERGED])
    image, title = dialog(win.mesh, app.MeshDialog)
    size = image.size() / 2
    pic = Picture(WIDTH, BAR + 270 + GAP + size.height() + 62)
    y = pic.toolbar("Build Mesh")
    pic.paste(before, 0, y)
    pic.paste(after, HALF + GAP, y)
    pic.label(10, y + 10, "Point cloud")
    pic.label(HALF + GAP + 10, y + 10, "Mesh")
    pic.arrow((HALF + GAP / 2 - 22, y + 135), (HALF + GAP / 2 + 22, y + 135))
    y += 270 + GAP
    pic.box(QRectF(0, y, WIDTH, size.height() + 62), "#e4e7ec")
    pic.window(image, title, (WIDTH - size.width()) / 2, y + 16)
    pic.save("build-mesh")


@picture
def smooth():
    images = []
    for layer in MESH, SMOOTH:
        scene([layer], markers=False)
        images.append(shot(HALF, 270, (-55, 15), 62, (24, 0, 32)))
    pair("smooth", "Smooth Mesh", ("Before", "After"), images)


@picture
def simplify():
    images = []
    for layer in SMOOTH, SIMPLE:
        scene([layer], markers=False)
        item = win.items[win.layers[0]]  # the program cannot show edges
        item.opts["drawEdges"], item.opts["edgeColor"] = True, (0.05, 0.08, 0.15, 1)
        item.updateGLOptions({GL.GL_POLYGON_OFFSET_FILL: True, "glPolygonOffset": (1, 1)})  # keeps the edges in front
        item.meshDataChanged()
        images.append(shot(HALF, 270, (-75, 12), 18, (-20, -20, 50)))
    pair("simplify", "Simplify Mesh", [f"{len(x.triangles):,} triangles" for x in (SMOOTH, SIMPLE)], images)


@picture
def transform_all():
    size = THIRD, 230
    camera(SIDE, 215, (0, 0, 24), flat=True)
    view.setFixedSize(*size)
    qt.processEvents()
    center = on_screen((SMOOTH.points.min(0) + SMOOTH.points.max(0)) / 2)
    offset = QPointF(46, -36)
    place = center + offset
    arm = 60
    start, end = (QPointF(place.x() + arm * math.cos(a), place.y() - arm * math.sin(a)) for a in (0.75, 0.1))
    level = drag(SMOOTH, (0, 0), (offset.x(), offset.y()))
    tilted = drag(level, (end.x(), end.y()), (start.x(), start.y()), True)
    images = []
    for layer in tilted, level, SMOOTH:
        scene([layer], axes=True, markers=False)
        images.append(shot(*size))
    images = [ghost(images[0], images[1]), ghost(images[1], images[2]), shot(*size, CORNER, 165, (0, 0, 22))]

    def highlight(pic, left, y):
        shift = QPointF(0, y)
        middle = QPointF(place.x() + 1.2 * arm * math.cos(0.42), place.y() - 1.2 * arm * math.sin(0.42))
        pic.arrow(start + shift, middle + shift, end + shift)
        pic.hint(left[0] + THIRD - 6, y + 224, "right", "Shift")
        pic.arrow(place + QPointF(left[1], y), center + QPointF(left[1], y))
        pic.hint(left[1] + THIRD - 6, y + 224, "right")

    panels("transform-all", "Transform scene", ("Front view: turn", "Move", "On the axis cross"), images, highlight)


@picture
def export():
    scene(ALL, 6, visible=[6])
    row = win.list.visualItemRect(win.list.item(6)).center()
    popup, _ = dialog(lambda: win._layer_menu(row), QMenu, lambda m: m.setActiveAction(m.actions()[1]))
    image = DOCK.grab(QRect(0, 0, DOCK.width(), 280)).toImage()
    form, name, kind = QFormLayout(), QLineEdit("Toy locomotive.stl"), QComboBox()
    kind.addItems([f"{f.upper()} (*.{f})" for f in process.MESH_FORMATS])
    form.addRow("File name:", name)
    form.addRow("Save as type:", kind)
    save = file_dialog(QWidget(), 330, 110, "Save", form)
    pic = Picture(WIDTH, 340, light=True)
    area = pic.paste(image, 16, 16, radius=0)
    x, y = area.x() + 130, area.y() + win.list.mapTo(DOCK, QPoint()).y() + row.y() + 4
    menu_area = pic.paste(popup, x, y, radius=0)
    pic.frame(QRectF(x + 2, menu_area.center().y() + 1, menu_area.width() - 4, menu_area.height() / 2 - 3))
    pic.cursor(menu_area.right() - 20, menu_area.center().y() + 11)
    pic.hint(area.right() + 52, y - 4, "right")
    area = pic.window(save, "Export Smoothed", 448, 70)
    pic.arrow((menu_area.right() + 8, menu_area.bottom() - 14), (area.center().x(), menu_area.bottom() - 14),
              (area.center().x(), area.bottom() + 12))
    pic.save("export")


if __name__ == "__main__":
    for name in sys.argv[1:] or PICTURES:
        PICTURES[name]()
    win.clean = win.layers  # nothing to save
    win.close()
