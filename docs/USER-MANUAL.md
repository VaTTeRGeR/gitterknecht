# Gitterknecht User Manual

For download and installation instructions see [README](../README.md#download-and-install).

The pictures show a toy locomotive that was scanned twice, the second time upside down. To follow along, open the folder [toy-locomotive](../examples/toy-locomotive) with `File > Open…`. The portable version has it in `examples`, next to `Gitterknecht.exe`.

1. [Quick-Start Guide](#1-quick-start-guide)
2. [Import scans](#2-import-scans)
3. [Projects](#3-projects)
4. [Window and navigation](#4-window-and-navigation)
5. [Tools](#5-tools): [Trimming](#trimming) · [Alignment](#alignment) · [Preparing the mesh](#preparing-the-mesh) · [Meshing](#meshing) · [Positioning](#positioning)
6. [Shortcuts](#6-shortcuts)
7. [Export](#7-export)
8. [Troubleshooting](#8-troubleshooting)

## 1. Quick-Start Guide

![Two scans of a toy locomotive are imported, trimmed, aligned, cleaned up, meshed and exported](manual-assets/workflow.webp)

1. **Import:** `Device > Import…` copies scans from the scanner, `File > Open…` loads them from disk. [More](#2-import-scans)
2. **Trim:** press `S`, drag a rectangle over unwanted points, press `Del`. [More](#trimming)
3. **Align:** with two or more scans, highlight the one that should stay in place and click **Align visible to selected**. [More](#alignment)
4. **Clean up** (optional): **Clean-up Surface under Markers**, then **Resample visible**. [More](#preparing-the-mesh)
5. **Mesh:** click **Build Mesh**, then **Smooth Mesh** and **Simplify Mesh** if needed. [More](#meshing)
6. **Export:** highlight the mesh in the list of checkpoints and press `Ctrl+E`. [More](#7-export)

Every step keeps its input as a hidden checkpoint, so you can always [go back](#checkpoints).

## 2. Import scans

### From the scanner (USB)

![Device menu and the list of scans on the scanner](manual-assets/import-usb.webp)

1. Close EXScan Rigil on the PC. Only one program can use the scanner at a time.
2. Connect the scanner by USB, switch it on and activate its *Connect EXScan Rigil* mode.
3. Choose `Device > Import…`, tick the scans and click **OK**. Ticking a group ticks all its scans.
4. If no project is open, choose an **empty folder** for the new one. The scans are copied into it.

The scans are then loaded with the resolution that was set on the scanner.

**Import Geometry only** (on by default) leaves out texture photos and points marked as background or deleted. The copy is much smaller. The files on the scanner never change.

### From an EXScan folder

![Choosing a group folder loads all its scans, a project folder only one](manual-assets/import-folder.webp)

1. Choose `File > Open…` and select a `Project_…` folder (one scan) or a `Group_…` folder (all its scans).
2. Set the [point spacing](#point-spacing).
3. If no project is open, choose an **empty folder** for the new one.

Scans are added to the open project. The originals are only read, and copied into the project when you save.

### Point spacing

![Point spacing dialog with time and memory estimate, and the locomotive with 0.5, 1 and 2 mm between points](manual-assets/point-spacing.webp)

The distance between points after loading. The suggested value is the resolution set on the scanner.

- **Smaller** keeps more detail, but needs more time and memory. The dialog shows an estimate for both.
- **Larger** is good for a quick look or for big parts.
- White-light scans are always loaded as they are, whatever you enter.

To change the spacing later, import the scan again from the list of [raw scans](#4-window-and-navigation).

## 3. Projects

### Save

![File menu, and the choice of an empty folder at the first save](manual-assets/save-project.webp)

`File > Save` (`Ctrl+S`) stores all checkpoints, including hidden ones, and a copy of the raw scans. If the project has no folder yet, you are asked for an **empty** one.

```
My project/
├── gitterknecht_prj.json   list of checkpoints
├── checkpoints/            one ply file per checkpoint
└── scans/                  copies of the raw scans
```

- To move or back up a project, close it and copy the whole folder.
- Before sharing a project, delete `scans`: raw scans contain the serial number of your scanner. The checkpoints still work without it.
- **Save** keeps your work for Gitterknecht. **[Export](#7-export)** writes a single checkpoint for other programs.

### Open, import, close

| Command | What it does |
|---|---|
| `Open…` on a saved project | Closes the current project and opens the other one |
| `Open…` on a scan or group | Adds the scans to the current project |
| `Import Project…` on a saved project | Adds a copy of its checkpoints and scans to the current project |
| `Import Project…` on a scan or group | Adds the scans and copies them right away, not only when saving |
| `Last Projects` | Opens one of the last 10 projects |
| `New Project` | Closes the current project and asks for a folder for a new one |
| `Close Project` | Empties the window; saved files stay |

You are asked before unsaved changes are lost. A project can only be open in one window at a time.

## 4. Window and navigation

![Main window with menus, toolbar, list of raw scans, list of checkpoints, 3D view and status bar](manual-assets/window.webp)

1. **Menus:** all commands with their shortcuts, except for **Transform selected** and **Transform scene**, which are only in the toolbar
2. **[Toolbar](#toolbar):** the tools in the order of the workflow
3. **Raw scans:** the groups and scans in the `scans` folder of the project, with their size on disk and the total below. Scans added with `Open…` appear after saving. Highlight one or more, with `Ctrl` or `Shift` as in other lists; a group stands for all its scans. Then right-click for:
   - **Import selected…** loads them again as new checkpoints, for example with another [point spacing](#point-spacing). Existing checkpoints stay. New checkpoints are at the original position of their scan, so align them again if needed.
   - **Rename…** (only for a single one) renames it together with its folder. This takes effect at once and cannot be undone with `Ctrl+Z`. Checkpoints keep their names.
   - **Delete selected** (`Del`) deletes the scans from the project folder after asking. This takes effect at once and cannot be undone: they do not go to the recycle bin. Checkpoints stay, but can no longer be loaded again with another point spacing.
4. **Checkpoints:** all point clouds and meshes, with the RAM they use. Hidden checkpoints use less, as they are not drawn. Below are the RAM the whole program uses right now, as in the Task Manager and including the steps kept for **Undo** and a running tool, and the size on disk of the checkpoints as last saved.
5. **3D view**
6. **Status bar:** results and hints. Look here if a tool seems to do nothing.

### Toolbar

![The buttons of the toolbar with their names](manual-assets/toolbar.webp)

Hover over a button for its name, its shortcut and a short explanation. The buttons are in four blocks: moving, tools for point clouds, **Build Mesh**, and tools for meshes. In a low window, the toolbar has more than one column.

Tools that cannot be used right now are gray, also in the menus. This depends on which [checkpoints](#checkpoints) are visible and highlighted: **Merge visible** needs two visible clouds, for example, **Smooth Mesh** a single highlighted mesh that is visible, and **Delete selected** some selected points or markers.

One of the first six buttons is always blue. It shows what the mouse does in the 3D view: move with [Transform selected](#transform-selected) or [Transform scene](#transform-scene), or [select points](#trimming).

### Mouse and view

![Left button rotates (right button while selecting), middle button pans, wheel zooms, right button moves the selected cloud or mesh, or the scene](manual-assets/mouse.webp)

> [!TIP]
> While a selection tool is on, the left button selects and the **right button** rotates the view. `Space` switches the tool off and on again.
>
> Without a selection tool, the right button moves the highlighted cloud or mesh, or the whole scene, see [Transform selected](#transform-selected) and [Transform scene](#transform-scene). `M` switches between the two, `Ctrl+Z` takes back an accidental move.

The **View** menu has standard views (front, top, …), perspective or orthographic projection, and switches for the axis cross, points, meshes and markers.

**Depth colors** (`D`) color points by their distance from you. Look straight at a surface: points floating above it get a different color.

![A spot floating above the roof of the locomotive is hard to see normally and clearly visible with depth colors](manual-assets/depth-colors.webp)

**Scale points with zoom** (on by default) draws points larger when you zoom in, so that they still look like a surface. Switch it off to see the single points.

### Checkpoints

![List of checkpoints with arrows, checkboxes and a highlighted row](manual-assets/layers.webp)

Tools work on either *visible* or *highlighted* checkpoints:

- **Visible** (checkbox): trimming, Align visible to selected, Merge visible, Clean-up Surface under Markers, Resample visible, Build Mesh
- **Highlighted** (click the name, or the cloud or mesh in the 3D view while no selection tool is on; a click next to all of them highlights none): Transform selected, Locally Align selected, Smooth Mesh, Simplify Mesh, Export, deleting a checkpoint. A dotted red box in the 3D view shows which one it is, if it is visible.

**Go back to an earlier step:** double-click its checkpoint. It is shown, and all checkpoints it was made from or that were made from it are hidden. Continue from there; the newer checkpoints stay in the list.

**Undo** (`Ctrl+Z`) takes back the last 20 changes, but not after closing the project. The checkpoints themselves are saved.

**Delete a checkpoint:** highlight it, then press `Del` while the list is active, or right-click it.

Checkpoints with more than 3 million points are drawn with fewer. All tools still use every point.

## 5. Tools

### Trimming

Select points, then delete them or keep only them. Selected points are red. Trimming works on point clouds, not on meshes.

Click a selection tool in the toolbar to switch it on, and again to switch it off. `Space` does the same with the last one used (at first Circle select).

| While selecting | Rectangle, Circle, Sphere | Area |
|---|---|---|
| New selection | drag | `Shift` + click |
| Add | `Shift` + drag | – |
| Subtract | `Ctrl` + drag | `Ctrl` + click |

> [!IMPORTANT]
> Rectangle, Circle and Area select everything behind them too, including the back of the part. Only Sphere stops at the front.

#### Rectangle select (`S`)

For large areas such as the table around the part. Drag a rectangle over the points.

![A rectangle is dragged over the table, seen from the side; its points turn red and are deleted](manual-assets/select-rectangle.webp)

#### Circle select (`C`)

For irregular shapes. Paint over the points; `Shift` + wheel changes the size.

![An object next to the locomotive is painted over with the circle, turns red and is deleted](manual-assets/select-circle.webp)

#### Sphere select (`B`)

For points on or just above a surface, without touching what is behind it. The sphere snaps to the frontmost point near the mouse. Paint over the points; `Shift` + wheel changes the size.

![The circle also selects the points on the other side of the boiler, the sphere only those in front](manual-assets/select-sphere.webp)

#### Area select (`R`)

For exact outlines with straight edges. Hold `Shift`, click the corners, then release `Shift`. You can rotate the view with the right button between selections.

![An area with five corners around the locomotive; the points inside are selected and kept, the table is removed](manual-assets/select-area.webp)

#### Delete selected (`Del`) and Keep selected (`Shift+Del`)

![The table is selected; Delete removes it, Keep removes the locomotive instead](manual-assets/trim.webp)

- The first edit of a scan creates a copy named `… edited`. The original is hidden, not changed.
- **Keep selected** removes the unselected points of *all* visible clouds. Hide those you want to keep whole.
- Selected markers are deleted from all checkpoints, also hidden ones. **Keep selected** leaves markers alone.

### Alignment

#### Align visible to selected

Moves all visible clouds onto the highlighted one automatically.

![Two scans apart, the dialog to choose the mode, and the scans aligned to one locomotive](manual-assets/align.webp)

1. Show the clouds to align and hide all others.
2. Highlight the cloud that should stay in place. If the highlighted checkpoint is hidden or a mesh, the first visible cloud in the list stays.
3. Click **Align visible to selected**. A dialog names the cloud that stays and those that are moved, with their colors. Choose the mode and click **OK** to start.
4. Check the result from several sides, especially with flat or symmetric parts.

| Mode | Aligns by | Use it for |
|---|---|---|
| **Geometry-based Alignment** (default) | The shape of the surfaces | Parts with a distinctive shape |
| **Marker-based Alignment** | Position, direction and size of the reference markers | Flat, symmetric or repetitive parts with markers on them |

- Trim the surroundings first. A table that was scanned with the part can mislead the geometry-based alignment.
- Clouds with less than 30 % overlap, or fewer than 4 matching markers, are not moved. Place them with **Transform selected**.
- Markers without a partner in the other scan are ignored, for example those on the table. If the table is aligned instead of the part, delete its markers from the scans and try again.

#### Transform selected

Places a cloud or mesh by hand if the automatic alignment fails.

![A scan is dragged onto another one with the right mouse button, then turned with Shift and the right button](manual-assets/move.webp)

1. Click **Transform selected** in the toolbar. This also leaves the selection tool.
2. Click a cloud or mesh in the 3D view, or highlight it in the list of checkpoints.
3. Drag with the **right button** to move it, with **`Shift` + right button** to turn it.
4. Rotate the view with the left button and repeat from other sides.
5. Finish with **Locally Align selected**. A rough position is enough.

#### Locally Align selected

Fits a roughly placed cloud exactly.

![A small offset between two scans disappears](manual-assets/refine.webp)

Highlight the cloud and click **Locally Align selected**. Only this cloud moves, onto the visible cloud it overlaps most. To choose the target yourself, hide the others.

#### Merge visible

Combines the visible clouds into one, for example to export them as a single file. Align them first.

![Two clouds become one](manual-assets/merge.webp)

You do not need this before meshing: the following tools combine all visible clouds themselves.

### Preparing the mesh

Both tools are optional. They combine all visible clouds into a new one and hide the originals.

#### Clean-up Surface under Markers

Reference markers leave small bumps in the scan. This replaces them with a smooth surface fitted to the points around them.

![A marker on the boiler, the uneven surface under it, and the smooth surface that replaces it](manual-assets/remove-markers.webp)

1. Show the aligned clouds. Select and delete markers that are not real ones.
2. Click **Clean-up Surface under Markers** and confirm the suggested values.
3. Check the result. `View > Markers` is switched off for this; switch it on again to see the markers. If a rim is left, go back and increase the **radius expansion**.

#### Resample visible

Reduces the number of points and the noise, so the mesh is built faster.

![Fewer and more even points after resampling](manual-assets/resample.webp)

Enter the new distance between points. The suggestion is twice the current one. Details and walls thinner than about twice the new distance get lost.

### Meshing

#### Build Mesh

Creates one surface from all visible clouds.

![A point cloud, the mesh built from it, and the dialog with the settings](manual-assets/build-mesh.webp)

| Setting | Effect |
|---|---|
| **Close holes, width in mm** | Closes holes up to this width; 0 leaves them open. The new surface is a guess. A width larger than the part also closes an open bottom. |
| **Remove loose pieces, area in %** | Removes pieces smaller than this share of the largest one; 0 keeps all. Also removes small parts that are not connected to the rest. |
| **Repair point cloud artifacts from tracking markers** | Runs [Clean-up Surface under Markers](#clean-up-surface-under-markers) with its suggested values first and keeps the cleaned cloud as a separate checkpoint. On by default if a visible cloud has markers, otherwise not available. Switch it off if you have already cleaned up the cloud: it keeps its markers, so the clean-up would run again. |

#### Smooth Mesh

Removes scanner noise from the highlighted visible mesh, but keeps its edges. Repeat for more.

![Noise on the surface is gone, the edges stay sharp](manual-assets/smooth.webp)

#### Simplify Mesh

Halves the number of triangles of the highlighted visible mesh, mostly in flat areas. Repeat for more. Use **Smooth Mesh** first, as noise makes flat areas look detailed. The picture shows the edges of the triangles, which Gitterknecht itself does not draw.

![Triangle edges on the side of the cab: half as many triangles, mostly larger ones in the flat area](manual-assets/simplify.webp)

### Positioning

#### Transform scene

Moves all clouds and meshes together, also hidden ones, for example to place the part on the axis cross for CAD.

![The tilted locomotive is turned and moved in the front view until it stands on the axis cross](manual-assets/transform-all.webp)

1. Choose a standard view, such as `View > Front`, and `View > Orthographic`.
2. Click **Transform scene** in the toolbar. This also leaves the selection tool. Drag with the **right button** to move, with **`Shift` + right button** to turn.
3. Repeat in the other standard views.

## 6. Shortcuts

### Project Actions

| Key | Action |
|---|---|
| `Ctrl+N` | New Project |
| `Ctrl+O` | Open Project |
| `Ctrl+I` | Import Project/Scan |
| `Ctrl+S` | Save Project |
| `Ctrl+E` | Export highlighted checkpoints |

### Point Cloud Trimming

| Key | Action |
|---|---|
| `S` | Rectangle select |
| `C` | Circle select |
| `B` | Sphere select |
| `R` | Area select |
| `Shift` + wheel | Adjust size of circle or sphere |
| `Del` | Delete selected points or markers |
| `Shift+Del` | Keep selected points |

### View Controls

| Key | Action |
|---|---|
| `Num 1` / `Ctrl+Num 1` | Front / Back |
| `Num 3` / `Ctrl+Num 3` | Right / Left |
| `Num 7` / `Ctrl+Num 7` | Top / Bottom |
| `Num 5` | Perspective / Orthographic |
| `D` | Depth-highlighting colors |

### General

| Key | Action |
|---|---|
| Click in the 3D view | Highlight the cloud or mesh there, or none next to all of them, while no selection tool is on |
| `Ctrl+Z` | Undo |
| `Space` | Leave the current selection tool, or return to the last one |
| `Esc` | Leave the current selection tool |
| `M` | Switch between Transform selected and Transform scene |
| Right button | Move the highlighted cloud or mesh, or the scene, with `Shift` turn it, while no selection tool is on |
| `Del` in the list of checkpoints | Delete highlighted checkpoints |
| `Del` in the list of raw scans | Delete highlighted scans from the disk |

## 7. Export

![Right-click a checkpoint, choose Export selected, enter a file name](manual-assets/export.webp)

1. Highlight one or more checkpoints in the list.
2. Press `Ctrl+E`, or right-click and choose **Export selected**.
3. Choose a file name and format for each checkpoint.

| Checkpoint | Formats |
|---|---|
| Mesh | `stl`, `ply`, `obj` |
| Point cloud | `ply`, `xyz` (both with normals) |

All coordinates are in **millimeters**. The files do not store the unit, so choose mm if the other program asks.

## 8. Troubleshooting

| Problem | Solution |
|---|---|
| *No scanner found / error on import* | Check the USB cable, switch the scanner on and activate its *Connect EXScan Rigil* mode. |
| *Cannot open the scanner* | Close EXScan Rigil on the PC. |
| *Too little overlap, not moved* | Try **Marker-based Alignment**. Or use **Transform selected**, then **Locally Align selected**. |
| *Too few matching markers, not moved* | Try **Geometry-based Alignment**. Or use **Transform selected**, then **Locally Align selected**. |
| *… does not touch another visible cloud* | Place the cloud closer with **Transform selected**. |
| Aligned in the wrong place | Undo and trim the surroundings. Try again, as the result can differ, try the other mode, or place the cloud by hand. |
| *A process in the process pool was terminated abruptly* | Probably out of memory. Close other programs, load with a larger point spacing, or use **Resample visible** before meshing. |
| The view does not rotate | Press `Esc` to leave the selection tool. |
| `Del` asks to delete a checkpoint or scan, not the points | The list is active. Cancel and use the **Delete selected** button. |
| A checkpoint is ticked but not shown | Switch on `View > Points` or `View > Meshes`. |
| The mesh has holes | Build it again with a larger hole width, or scan the area again. |
| Small bits float around the mesh | Trim them from the cloud, or build the mesh with a larger percentage for loose pieces. |
| Part of the mesh is missing | Build it again with 0 % for loose pieces. |
| *… is already open in another window* | Close the project in the other Gitterknecht window. |
| *… is open on …, or was not closed properly there* | Close the project on the other computer. Only choose **Yes** if it is no longer open there: otherwise whoever saves last overwrites the changes of the other. |
