"""Builds the portable program into dist/, with the library versions named in licenses.txt. The zip also contains
the source code of libusb and FFmpeg, which the LGPL 2.1 wants at the same place as the program."""
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gitterknecht import __version__

DIST = ROOT / "dist"
LIBUSB = "https://github.com/libusb/libusb/releases/download/v{0}/libusb-{0}.tar.bz2"
LIBUSB_SHA256 = "fea36f34f9156400209595e300840767ab1a385ede1dc7ee893015aea9c6dbaf"  # of 1.0.30
# The revision in Open3D.dll: Open3D's 3rdparty/webrtc/webrtc_build.sh names a WebRTC commit, whose DEPS file names this.
# Not in the repository. Download: https://chromium.googlesource.com/chromium/third_party/ffmpeg/+archive/(revision).tar.gz
FFMPEG = ROOT / "ffmpeg/ffmpeg-64c21ea132c48271dd3ce497eeb008187eb7d3f1.tar.gz"
FFMPEG_OPEN3D = "0.20.0"
# Not gitterknecht/__main__.py: PyInstaller searches the folder of this file first, where usb.py would hide pyusb.
ENTRY = """from multiprocessing import freeze_support
from gitterknecht.app import main

if __name__ == "__main__":
    freeze_support()  # worker processes start here too
    main()
"""


def main():
    names = (ROOT / "gitterknecht/licenses.txt").read_text(encoding="utf-8").split("\nALL LIBRARIES\n")[1].split("\n===")[0]
    pins = dict(re.findall(r"^- ([\w-]+) (\d[\w.]*)$", names, re.M))
    python = pins.pop("Python")
    if platform.python_version() != python:
        sys.exit(f"licenses.txt names Python {python}, this is {platform.python_version()}.")
    pins["PySide6-Essentials"] = pins["shiboken6"] = re.search(r"\(PySide6, shiboken6\) ([\d.]+)", names)[1]
    if pins["open3d"] != FFMPEG_OPEN3D or not FFMPEG.exists():
        sys.exit(f"The FFmpeg source code for open3d {pins['open3d']} is missing, FFMPEG in utils/build.py says where to get it.")
    libusb = re.search(r"^- libusb ([\d.]+):", names, re.M)[1]

    DIST.mkdir(exist_ok=True)
    with urllib.request.urlopen(LIBUSB.format(libusb)) as response:
        source = response.read()
    if hashlib.sha256(source).hexdigest() != LIBUSB_SHA256:
        sys.exit("The libusb source code has a wrong checksum.")

    with tempfile.TemporaryDirectory() as temp:  # not in this folder, which may be synced
        temp = Path(temp)
        subprocess.run([sys.executable, "-m", "venv", temp / "venv"], check=True)
        python = temp / "venv/Scripts/python.exe"
        subprocess.run([python, "-m", "pip", "install", "-q", "--disable-pip-version-check", "pyinstaller==6.22.3",
                        *(f"{name}=={version}" for name, version in pins.items())], check=True)
        (temp / "entry.py").write_text(ENTRY)
        # One folder instead of one file, so that users can replace the LGPL libraries.
        subprocess.run([python, "-m", "PyInstaller", "--log-level", "WARN", "--windowed", "--name", "Gitterknecht",
                        "--icon", ROOT / "gitterknecht/assets/app-icons/gitterknecht.ico",
                        "--paths", ROOT, "--add-data", f"{ROOT / 'gitterknecht/licenses.txt'};gitterknecht",
                        "--add-data", f"{ROOT / 'gitterknecht/assets'};gitterknecht/assets",
                        "--collect-binaries", "libusb_package", "--exclude-module", "tkinter",
                        "--distpath", temp / "dist", "--workpath", temp / "work", "--specpath", temp, temp / "entry.py"],
                       check=True, cwd=temp,
                       # Windows only, or DLLs of other programs on the PATH (Java, Git) get into the build.
                       env=os.environ | {"PATH": os.path.expandvars(r"%SystemRoot%\System32")})
        internal = temp / "dist/Gitterknecht/_internal"
        for path in internal.glob("libusb*.dll"):
            path.unlink()  # a copy of the one in libusb_package, and libusb0.dll if this PC has it
        (internal / f"libusb_package/libusb-{libusb}.tar.bz2").write_bytes(source)
        shutil.copy(FFMPEG, internal / "open3d")
        shutil.copytree(ROOT / "examples", temp / "dist/Gitterknecht/examples")
        shutil.make_archive(DIST / f"Gitterknecht-{__version__}-windows-x64", "zip", temp / "dist", "Gitterknecht")


if __name__ == "__main__":
    main()
