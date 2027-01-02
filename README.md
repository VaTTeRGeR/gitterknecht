![Collage of a valve cover scan during different processing stages in Gitterknecht.](docs/manual-assets/BANNER.png)

# Gitterknecht

**Gitterknecht** */ˈɡɪtɐˌknɛçt/*: German **Gitter** (mesh, lattice, grating) + **Knecht** (servant, minion, helper)

Open-source tool for **efficiently postprocessing point clouds** exported from **EinScan Rigil** series scanners.

> [!NOTE]
> Experimental and unofficial. Not affiliated with, endorsed or supported by SHINING 3D.

![Gitterknecht window with two aligned scans of a toy locomotive, the list of checkpoints and the toolbar.](docs/manual-assets/window-small-example.png)

## Features

- **Graphical User Interface** with mouse control and keyboard shortcuts
- **Import** multi-scan projects from your EinScan Rigil or Rigil Lite
- **Trim** point clouds with rectangle, circle, sphere and area selection
- **Auto align** scans using reference markers or scan geometry...
- ...or **manually align** using the hand-align and refine workflow
- **Fix marker artifacts** on flat and curved surfaces before meshing
- **Resample** point clouds for faster meshing and uniform density
- **Meshing** with separate smoothing and simplification tools
- **Export** point clouds as `ply` or `xyz`, meshes as `stl`, `ply` or `obj`
- **Checkpoints** of intermediate steps avoid restarting from scratch

![Two raw scans of a toy locomotive are aligned and trimmed into one point cloud, then cleaned of marker artifacts, meshed and smoothed.](docs/manual-assets/edit-process.png)

## Limitations

Gitterknecht processes exported scan data after scanning is finished, it does **not support**:
- Manual one-by-one hole filling
- Texture mapping onto the mesh or point cloud
- File import from the scanner via Wi-Fi hotspot
- Live scanning / reconstruction via USB or WiFi
- Linux and macOS are not tested and will need work

> [!NOTE]
> Only tested with Rigil Lite, 6mm markers, Windows 10, USB2.0\
> If you have **suggestions** or **issues**, please open a ticket here!

## Download and Install

A portable version running on 64-bit Windows is provided on the [Releases page](https://github.com/VaTTeRGeR/gitterknecht/releases).

Simply unpack `Gitterknecht-…-windows-x64.zip` in a folder of your choice and start `Gitterknecht.exe`.

No scanner at hand? The folder `examples` in it has a [synthetic scan](examples/README.md) to try.

## User Manual

See [USER-MANUAL.md](docs/USER-MANUAL.md) for the workflow, all tools and troubleshooting.

## Running from Source

Needs Windows and [Python](https://www.python.org/downloads/) 3.14 or newer on the PATH.

```
run.bat
```

First start will install the dependencies into a local `.venv`. To open a project folder directly, drop it on `run.bat`.

## Development

```
.venv\Scripts\python -m gitterknecht                      # start with error output
.venv\Scripts\python -m unittest utils.test_gitterknecht  # runs unit-test suite
utils\build_dist_zip_portable.bat                         # portable version, into dist/
```

| Module | Content |
|---|---|
| `gitterknecht/app.py` | GUI (PySide6) |
| `gitterknecht/process.py` | Filtering, alignment, resampling, meshing, export (Open3D) |
| `gitterknecht/project.py` | Reads scan folders |
| `gitterknecht/estimate.py` | Predicts load time and RAM |
| `gitterknecht/usb.py` | USB File transfer |
| `gitterknecht/assets/app-icons/` | Icon of the program; the `png` and `ico` are rendered from the `svg` files (`small`: up to 20 px) |
| `gitterknecht/assets/tool-icons/` | Icons of the toolbar |

## License

Gitterknecht is released under the [MIT License](LICENSE). The licenses of the bundled libraries are listed in [licenses.txt](gitterknecht/licenses.txt).
