"""
Read-only USB client for the EinScan Rigil Lite.
"""
import itertools
import shutil
import struct
import time
import uuid
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path, PurePosixPath

import cbor2
import libusb_package
import numpy as np
import usb.core
import usb.util

from . import project

VID, PID, HID, INTERFACE = 0x2207, 0x001F, 1, 2
PING, COMMAND, DATA, REQUEST, REPLY, GOODBYE = 3, 4, 6, 7, 8, 9  # observed message types
CONNECT, DISCONNECT = 768, 769  # COMMAND messages
LIST_DIR, DOWNLOAD = 0x33, 0x34  # operations of DATA messages
BLOCK = 8 * 1024 * 1024 - 300  # file part per request
OPEN = 4  # most file parts requested at the same time
READ = 1024 * 1024
TIMEOUT = 8  # seconds


class ScannerError(Exception):
    pass


class NoAnswer(ScannerError):
    pass


# --- encoding: big-endian Qt QDataStream ---

def _bytes(b):
    return b"\xff" * 4 if b is None else struct.pack(">I", len(b)) + b


def _string(s):
    return _bytes(s.encode("utf-16-be"))


class _Reader:
    def __init__(self, data):
        self.data, self.pos = memoryview(data), 0

    def unpack(self, fmt):
        value, = struct.unpack_from(">" + fmt, self.data, self.pos)
        self.pos += struct.calcsize(">" + fmt)
        return value

    def bytes(self):
        n = self.unpack("I")
        if n == 0xFFFFFFFF:  # Qt's null value
            return b""
        if self.pos + n > len(self.data):
            raise ScannerError("Truncated message")
        self.pos += n
        return self.data[self.pos - n:self.pos]

    def string(self):
        return str(self.bytes(), "utf-16-be")


_CRC = np.array([zlib.crc32(bytes([i]), 0xFFFFFFFF) ^ 0xFFFFFFFF for i in range(256)], "<u4")
_STEP = np.bitwise_xor.reduce(_CRC.view(np.uint8).reshape(-1, 4), axis=1)


def _crc(data):
    """
    Weird CRC-32 variant: whole blocks of 8 bytes are read 4 bytes at a time, with one table for all of them.
    It gives the checksum of every listing and download request and every completely recorded download reply.
    """
    blocks = len(data) // 8 * 8
    x = np.bitwise_xor.reduce(np.frombuffer(data, np.uint8, blocks).reshape(-1, 4), axis=1)
    step = _STEP
    while len(x) > 1:  # joins neighbours; possible because every step is linear
        if len(x) % 2:
            x = np.append(np.uint8(0), x)
        x, step = step[x[::2]] ^ x[1::2], step[step]
    crc = int(_CRC[x[0]]) if blocks else 0
    for byte in data[blocks:]:
        crc = int(_CRC[(crc ^ byte) & 0xFF]) ^ (crc >> 8)
    return crc


def _checksum(op, payload, tag, flag):
    return str(_crc(b"".join((bytes([op]), _bytes(payload), _bytes(tag), bytes([flag]))))).encode()


def encode_operation(op, payload, tag, checksum):
    return b"".join((bytes([op]), _bytes(payload), _bytes(checksum), _bytes(tag), b"\0"))


def encode_message(kind, body, package_id):
    message = bytes([1, kind]) + _bytes(body)
    return struct.pack(">BBBBII", 1, 1, 0, 1, package_id, len(message)) + message


def encode_report(kind, body=b""):
    return _bytes(bytes([1, kind]) + body).ljust(1023, b"\0")  # all HID reports have this size


def encode_ping():
    return encode_report(PING, _string(datetime.now().isoformat(" ", "milliseconds")))


def encode_list_dir(path, seq):
    payload = _string(path)
    # The checksum of a listing only fits with a null tag, although the message has a tag.
    return encode_operation(LIST_DIR, payload, struct.pack(">Q", seq), _checksum(LIST_DIR, payload, None, 0))


def encode_download(path, start, end, tag):
    payload = _string(path) + struct.pack(">QQ", start, end)
    return encode_operation(DOWNLOAD, payload, tag, _checksum(DOWNLOAD, payload, tag, 0))


def local_path(base, remote, folder):
    """Where to store `remote`, a path sent by the device, below `folder`."""
    parts = PurePosixPath(remote).relative_to(PurePosixPath(base)).parts
    if not parts or any(p == ".." or set(p) & set('\\:') for p in parts):
        raise ScannerError(f"Unsafe file name from scanner: {remote}")
    return Path(folder, *parts)


def _store(target, start, end, reply):
    """Check the reply with bytes start..end (inclusive) of a file and write them to the existing file `target`."""
    tag, payload, checksum, flag = reply
    r = _Reader(payload)
    r.string(), r.unpack("Q"), r.unpack("Q")  # session UUID, 0, start
    data = r.bytes()
    if len(data) != end - start + 1 or checksum != _checksum(DOWNLOAD, payload, tag, flag):
        raise ScannerError(f"Transfer error in {target.name}")
    with open(target, "r+b") as f:
        f.seek(start)
        return f.write(data)


class Scanner:
    def __init__(self):
        self.device = usb.core.find(idVendor=VID, idProduct=PID, backend=libusb_package.get_libusb1_backend())
        if self.device is None:
            raise ScannerError("No scanner found. Connect it by USB, switch it on and activate the 'Connect EXScan Rigil' mode.")
        try:
            usb.util.claim_interface(self.device, HID)
            usb.util.claim_interface(self.device, INTERFACE)
            config = self.device.get_active_configuration()
        except (usb.core.USBError, NotImplementedError) as e:
            self.close()
            raise ScannerError(f"Cannot open the scanner. Is EXScan Rigil still running? ({e})") from e

        def endpoint(interface, direction):
            return usb.util.find_descriptor(config[(interface, 0)], custom_match=lambda e: (
                usb.util.endpoint_direction(e.bEndpointAddress) == direction))

        self.hid, self.hid_in = endpoint(HID, usb.util.ENDPOINT_OUT), endpoint(HID, usb.util.ENDPOINT_IN)
        self.out, self.in_ = endpoint(INTERFACE, usb.util.ENDPOINT_OUT), endpoint(INTERFACE, usb.util.ENDPOINT_IN)
        self.count = 0

    def close(self):
        usb.util.dispose_resources(self.device)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _command(self, message):
        """Send a command over HID and return the scanner's answer."""
        self.hid.write(encode_ping(), TIMEOUT * 1000)
        self.hid.write(encode_report(COMMAND, _bytes(cbor2.dumps(message))), TIMEOUT * 1000)
        deadline = time.monotonic() + TIMEOUT
        while time.monotonic() < deadline:
            try:
                r = _Reader(_Reader(self.hid_in.read(1024, TIMEOUT * 1000)).bytes())
            except usb.core.USBTimeoutError as e:
                raise NoAnswer("The scanner did not answer") from e
            r.unpack("B")
            if r.unpack("B") == COMMAND:
                answer = cbor2.loads(bytes(r.bytes()))
                if all(answer.get(key) == message[key] for key in ("messageId", "machineUniqueId")):
                    return answer
        raise NoAnswer("The scanner did not answer")

    def _connect(self):
        """
        Connect and disconnect, as after a restart the scanner ignores file requests until a PC has connected once.
        Hello messages like observed, the need for them was found by testing with a scanner.
        """
        name = str(uuid.uuid4())
        answer = self._command({"cmd": "openDeviceRet", "connectType": 4, "frameId": 0, "hostName": "Gitterknecht",
                                "machineUniqueId": name, "messageId": CONNECT, "protocolVersion": "1.9", "respData": ""})
        if not answer.get("result"):
            raise ScannerError(f"The scanner refused the connection (error {answer.get('error')})")
        self._command({"deviceSerialNumber": answer["deviceSerialNumber"], "frameId": 1, "machineUniqueId": name,
                       "messageId": DISCONNECT})
        self.hid.write(encode_report(GOODBYE), TIMEOUT * 1000)

    def _send(self, kind, body):
        # The ping every second keep the connection alive. Testing showed that the scanner does not answer without one.
        self.hid.write(encode_ping(), TIMEOUT * 1000)
        self.count += 1
        data = encode_message(kind, body, self.count)
        self.out.write(data, TIMEOUT * 1000)
        if len(data) % self.out.wMaxPacketSize == 0:
            self.out.write(b"", TIMEOUT * 1000)  # marks the end, a USB convention; no message has yet had such a length

    def _read_message(self):
        """
        One USB transfer: length, then the header (1, 1 + padding, 0, 1, package, size), then the message.
        One byte of padding follows if the transfer would otherwise be a multiple of 512 bytes.
        """
        data = bytearray()
        while True:
            try:
                part = self.in_.read(READ, TIMEOUT * 1000)
            except usb.core.USBTimeoutError as e:
                raise NoAnswer("The scanner did not answer") from e
            data += part
            valid = len(data) >= 16 and data[4:6] in (b"\1\1", b"\1\2")
            if len(part) < READ or (valid and len(data) >= 4 + int.from_bytes(data[:4], "big")):
                break
        if not valid:
            return None  # rest of an interrupted earlier transfer
        if data[6:8] != b"\0\1":  # Always the same?
            raise ScannerError(f"Unknown message format from scanner ({data[6]}, {data[7]})")
        size = int.from_bytes(data[12:16], "big")
        if len(data) < 16 + size:
            raise ScannerError("Incomplete message from scanner")
        return memoryview(data)[16:16 + size]

    def _receive(self, kind, match):
        """Wait for the message for which match(body) is not None; may also have messages that weren't requested."""
        deadline = time.monotonic() + TIMEOUT
        while time.monotonic() < deadline:
            data = self._read_message()
            if data is None:
                continue
            message = _Reader(data)
            message.unpack("B")
            if message.unpack("B") == kind and (result := match(message.bytes())) is not None:
                return result
        raise NoAnswer("The scanner did not answer")

    def request(self, name):
        number = self.count + 1

        def match(body):
            reply = cbor2.loads(bytes(body))
            return reply if reply.get("id") == number else None

        self._send(REQUEST, cbor2.dumps({"funcName": name, "id": number, "params": {"QString": "Hello"}}))
        reply = self._receive(REPLY, match)
        if reply.get("ErrorCode"):
            raise ScannerError(f"{name} failed with error {reply['ErrorCode']}")
        return reply["result"]

    def _reply(self, op, tags):
        """(tag, payload, checksum, flag) of the next reply to one of the requests `tags`."""
        def match(body):
            if not body or body[0] != op:
                return None
            r = _Reader(body)
            r.unpack("B")
            payload, checksum, tag = r.bytes(), bytes(r.bytes()), bytes(r.bytes())
            return (tag, payload, checksum, r.unpack("B")) if tag in tags else None

        return self._receive(DATA, match)

    def projects(self):
        """{group name: [{"Name", "Path", "Size", "DateTime", ...}, ...]}"""
        return self.request("projectsInfo")

    def status(self):
        """Battery level and used storage, both 0 to 1."""
        info = self.request("deviceInfo")
        free, total = map(float, info["devStorageState"].split("/"))
        return info["batteryValue"], 1 - free / total

    def list_dir(self, path):
        """All files below `path` as (path, size)."""
        seq = self.count
        self._send(DATA, encode_list_dir(path, seq))
        _, payload, _, _ = self._reply(LIST_DIR, [struct.pack(">Q", seq)])
        r = _Reader(payload)
        entries = [(r.string(), r.unpack("Q"), r.unpack("?")) for _ in range(r.unpack("I"))]
        return [(name, size) for name, size, is_file in entries if is_file]

    def _read_parts(self, parts):
        """
        Yield (target, start, end, reply) for each (path, target, start, end), in the order of the replies.
        Seems to sometimes differ from the order of the requests.
        """
        parts, waiting, again = iter(parts), {}, False
        while True:
            for part in itertools.islice(parts, OPEN - len(waiting)):
                path, _, start, end = part
                tag = f"{uuid.uuid4()}|{path}|{start}|{end}".encode()
                self._send(DATA, encode_download(path, start, end, tag))
                waiting[tag] = part
            if not waiting:
                return
            try:
                reply = self._reply(DOWNLOAD, waiting)
            except NoAnswer:
                if again:
                    raise
                again = True  # replies are sometimes lost;
                for tag, (path, _, start, end) in waiting.items():
                    self._send(DATA, encode_download(path, start, end, tag))
                continue
            again = False
            yield *waiting.pop(reply[0])[1:], reply

    def download(self, remote, folder, progress=lambda done, total: None, trim=False):
        """
        Copy a project from the scanner to the new folder `folder`. An error raised by `progress` stops it.
        With `trim`, the copy has no texture photos and no deleted points.
        """
        folder = Path(folder)
        if folder.exists():
            raise ScannerError(f"{folder} already exists")
        self._connect()
        files = self.list_dir(remote)
        if not files:
            raise ScannerError(f"{remote} is empty")
        if trim:
            files = [x for x in files if not PurePosixPath(x[0]).match("frame0/TexFile_*.dat")]
        total, done = sum(size for _, size in files), 0
        # Only a complete copy gets the final name.
        partial = folder.with_name(f"{folder.name}.{uuid.uuid4().hex[:8]}.part")
        try:
            parts = []
            for name, size in files:
                target = local_path(remote, name, partial)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
                parts += [(name, target, start, min(start + BLOCK, size) - 1) for start in range(0, size, BLOCK)]
            # The scanner has to wait while nobody reads, so another thread checks and writes the parts.
            with ThreadPoolExecutor(1) as writer:
                writing = deque()
                for part in self._read_parts(parts):
                    writing.append(writer.submit(_store, *part))
                    while len(writing) > 2 or (writing and writing[0].done()):  # a slow disk must not fill the RAM
                        done += writing.popleft().result()
                        progress(done, total)
                for stored in writing:
                    done += stored.result()
                    progress(done, total)
            if trim:
                project.trim(partial)
                progress(done, total)  # the last chance to cancel
            partial.rename(folder)
        except BaseException:
            shutil.rmtree(partial, ignore_errors=True)
            raise
