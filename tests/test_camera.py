"""Brio node selection, and Eyes when the webcam is absent or injected."""

import struct
import time

import numpy as np
import pytest

import camera
from camera import Eye, _ask_format, camera_device, format_size, mjpg_format
from colors import Eyes

CAPTURE = camera._V4L2_CAP_VIDEO_CAPTURE
M2M = camera._V4L2_CAP_VIDEO_M2M
DEVICE_CAPS = camera._V4L2_CAP_DEVICE_CAPS


def _querycap(caps: int, device_caps: int) -> bytes:
    buf = bytearray(104)
    struct.pack_into("<II", buf, 84, caps, device_caps)
    return bytes(buf)


def test_mjpg_request_carries_both_axes_and_the_mjpg_fourcc():
    buf = mjpg_format(1280, 720)
    assert format_size(buf) == (1280, 720)
    _width, _height, fourcc = struct.unpack_from("<III", buf, camera._PIX_OFFSET)
    assert fourcc == camera._V4L2_PIX_FMT_MJPEG
    assert struct.unpack_from("<I", buf, 0)[0] == camera._V4L2_BUF_TYPE_VIDEO_CAPTURE


def test_brio_by_id_is_preferred_over_other_nodes(tmp_path, monkeypatch):
    by_id = tmp_path / "by-id"
    by_id.mkdir()
    later = by_id / "usb-046d_Brio_100_ZZZ-video-index0"
    first = by_id / "usb-046d_Brio_100_AAA-video-index0"
    later.write_bytes(b"")
    first.write_bytes(b"")
    (by_id / "usb-other-video-index0").write_bytes(b"")

    def boom(_path):
        raise AssertionError("a Brio by-id node does not need QUERYCAP")

    monkeypatch.setattr(camera, "_captures", boom)
    chosen = camera_device(by_id=by_id, sysfs=tmp_path / "no-sysfs", dev=tmp_path / "no-dev")
    assert chosen == str(first)


def test_scan_skips_the_venus_codec_and_returns_the_capture_node(tmp_path, monkeypatch):
    sysfs = tmp_path / "sys"
    sysfs.mkdir()
    (sysfs / "video0").mkdir()
    (sysfs / "video2").mkdir()
    (sysfs / "not-video").mkdir()
    answers = {
        "/dev/video0": False,
        "/dev/video2": True,
    }
    monkeypatch.setattr(camera, "_captures", lambda path: answers[path])
    chosen = camera_device(by_id=tmp_path / "no-by-id", sysfs=sysfs, dev=tmp_path)
    assert chosen == "/dev/video2"


def test_no_capture_node_raises(tmp_path, monkeypatch):
    dev = tmp_path / "dev"
    dev.mkdir()
    (dev / "video0").write_bytes(b"")
    monkeypatch.setattr(camera, "_captures", lambda _path: False)
    with pytest.raises(RuntimeError, match="no capture node"):
        camera_device(by_id=tmp_path / "no-by-id", sysfs=tmp_path / "no-sysfs", dev=dev)


def test_querycap_rejects_m2m_and_accepts_capture(monkeypatch):
    specs: dict[str, tuple[int, int] | None] = {}
    opened: list[str] = []
    closed: list[int] = []

    def fake_open(path, _flags):
        if path not in specs:
            raise OSError(path)
        opened.append(path)
        return len(opened)

    def fake_ioctl(_fd, request, buf, _mutate=True):
        assert request == camera._VIDIOC_QUERYCAP
        spec = specs[opened[-1]]
        if spec is None:
            raise OSError("ioctl")
        struct.pack_into("<II", buf, 84, spec[0], spec[1])

    monkeypatch.setattr(camera.os, "open", fake_open)
    monkeypatch.setattr(camera.os, "close", lambda fd: closed.append(fd))
    monkeypatch.setattr(camera.fcntl, "ioctl", fake_ioctl)

    specs["/dev/video0"] = (DEVICE_CAPS | CAPTURE, M2M)
    assert camera._captures("/dev/video0") is False
    specs["/dev/video2"] = (DEVICE_CAPS | M2M, CAPTURE)
    assert camera._captures("/dev/video2") is True
    # Without the device-caps flag, the capability word itself is used.
    specs["/dev/video3"] = (CAPTURE, M2M)
    assert camera._captures("/dev/video3") is True
    specs["/dev/video9"] = None
    assert camera._captures("/dev/video9") is False
    assert camera._captures("/dev/missing") is False
    assert closed == [1, 2, 3, 4]


def test_stuck_four_by_three_gets_one_usb_reset(monkeypatch):
    sizes = [(640, 480), (1280, 720)]
    resets: list[str] = []

    def request(_device, width, height):
        return sizes.pop(0) if sizes else (width, height)

    monkeypatch.setattr(camera, "request_mjpg", request)
    monkeypatch.setattr(camera, "usb_reset", lambda device: resets.append(device))
    monkeypatch.setattr(camera.time, "sleep", lambda _seconds: None)
    camera._reset_at = None
    try:
        assert _ask_format("/dev/video2", 1280, 720) == (1280, 720)
        assert resets == ["/dev/video2"]
        # A second miss inside the cooldown does not reset again.
        monkeypatch.setattr(camera, "request_mjpg", lambda _device, _w, _h: (640, 480))
        assert _ask_format("/dev/video2", 1280, 720) == (640, 480)
        assert resets == ["/dev/video2"]
    finally:
        camera._reset_at = None


class _Cap:
    def __init__(self, frames):
        self.frames = list(frames)
        self.released = False

    def read(self):
        if not self.frames:
            return False, None
        return self.frames.pop(0)

    def release(self):
        self.released = True


def test_three_failed_reads_reopen_on_the_capture_thread(monkeypatch):
    red = np.zeros((8, 8, 3), np.uint8)
    red[:] = (0, 0, 180)
    first = _Cap([(False, None), (False, None), (False, None)])
    second = _Cap([(True, red)])
    caps = [first, second]

    monkeypatch.setattr(camera, "camera_device", lambda: "/dev/video2")
    monkeypatch.setattr(camera, "open_capture", lambda _device: caps.pop(0))
    monkeypatch.setattr(camera.time, "sleep", lambda _seconds: None)

    eye = Eye()
    try:
        eye.start()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and eye.seen < 1:
            time.sleep(0.02)
        assert eye.seen == 1
        frame = eye.latest()
        assert frame is not None and frame.shape == red.shape
        assert first.released
    finally:
        eye.close()
    assert eye._thread is not None
    assert not eye._thread.is_alive()


def test_close_stops_the_retry_when_no_camera_exists(monkeypatch):
    monkeypatch.setattr(
        camera,
        "camera_device",
        lambda: (_ for _ in ()).throw(RuntimeError("camera: no capture node")),
    )
    eye = Eye()
    eye.start()
    time.sleep(0.05)
    assert eye._thread is not None and eye._thread.is_alive()
    eye.close()
    assert not eye._thread.is_alive()
    assert eye.latest() is None


def test_injected_frame_does_not_open_a_camera(monkeypatch):
    monkeypatch.setattr(
        camera,
        "camera_device",
        lambda: (_ for _ in ()).throw(AssertionError("camera opened")),
    )
    eyes = Eyes()
    eyes.frame = np.zeros((8, 8, 3), np.uint8)
    _left, _right, fractions = eyes.read()
    eyes.close()
    assert fractions["red_l"] == 0.0
    assert eyes._eye is None


def test_missing_opencv_stays_dark(monkeypatch, capsys):
    monkeypatch.setattr("colors.cv2", None)
    eyes = Eyes()
    try:
        left, right, fractions = eyes.read()
        again, _, _ = eyes.read()
    finally:
        eyes.close()
    assert np.all(left == 0.0) and np.all(right == 0.0) and np.all(again == 0.0)
    assert fractions == {"red_l": 0.0, "red_r": 0.0, "blue_l": 0.0, "blue_r": 0.0}
    assert eyes._eye is None
    notes = [line for line in capsys.readouterr().out.splitlines() if line.startswith("camera:")]
    assert notes == ["camera: OpenCV が無いので、画面は暗いままです"]


def test_eyes_read_counts_a_frame_from_the_capture_thread(monkeypatch):
    import cv2

    pixel = np.uint8([[[340 // 2, 220, 180]]])
    bgr = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
    frame = np.zeros((24, 64, 3), np.uint8)
    frame[:] = bgr
    cap = _Cap([(True, frame)])
    monkeypatch.setattr(camera, "camera_device", lambda: "/dev/video2")
    monkeypatch.setattr(camera, "open_capture", lambda _device: cap)
    eyes = Eyes()
    try:
        deadline = time.monotonic() + 2.0
        fractions = eyes.fractions
        while time.monotonic() < deadline:
            _left, _right, fractions = eyes.read()
            if fractions["red_l"] == 1.0:
                break
            time.sleep(0.02)
        assert fractions["red_l"] == 1.0
        assert fractions["blue_l"] == 0.0
    finally:
        eyes.close()
    assert eyes._eye is None
    assert cap.released
