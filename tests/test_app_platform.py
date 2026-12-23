"""The 3D view needs X11 windows on Linux, also in a Wayland session."""

from __future__ import annotations

import os
import sys

import pytest

from ui_desktop.app import use_x11_for_the_3d_view


@pytest.mark.parametrize(
    "platform, env, expected",
    [
        ("linux", {"WAYLAND_DISPLAY": "wayland-1", "DISPLAY": ":0"}, "xcb"),
        ("linux", {"WAYLAND_DISPLAY": "wayland-1", "DISPLAY": ":0", "QT_QPA_PLATFORM": "offscreen"}, "offscreen"),
        ("linux", {"WAYLAND_DISPLAY": "wayland-1"}, None),  # no XWayland to use
        ("linux", {"DISPLAY": ":0"}, None),  # Qt takes X11 by itself
        ("win32", {"WAYLAND_DISPLAY": "wayland-1", "DISPLAY": ":0"}, None),
    ],
)
def test_wayland_sessions_use_x11_windows(monkeypatch, platform, env, expected):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(os, "environ", dict(env))
    use_x11_for_the_3d_view()
    assert os.environ.get("QT_QPA_PLATFORM") == expected
