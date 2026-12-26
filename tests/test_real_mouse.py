"""Picking with real mouse clicks, on a virtual screen, at 1.0x and 1.45x scaling (Linux with Xvfb and xdotool; skipped elsewhere)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not (sys.platform.startswith("linux") and shutil.which("Xvfb") and shutil.which("xdotool")), reason="needs Xvfb and xdotool")
SCALES = ("1.0", "1.45")


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """scale -> {case: what was picked}; both scales run at the same time, each on its own screen."""
    started = []
    try:
        for scale in SCALES:
            read, write = os.pipe()
            screen = subprocess.Popen(
                ["Xvfb", "-displayfd", str(write), "-screen", "0", "1920x1300x24", "-nolisten", "tcp"], pass_fds=(write,),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.close(write)
            with os.fdopen(read) as told:
                display = f":{told.readline().strip()}"
            env = {k: v for k, v in os.environ.items() if k != "WAYLAND_DISPLAY"} | {
                "DISPLAY": display, "QT_QPA_PLATFORM": "xcb", "QT_SCALE_FACTOR": scale, "LIBGL_ALWAYS_SOFTWARE": "1", "LP_NUM_THREADS": "2",
                "XDG_CONFIG_HOME": str(tmp_path_factory.mktemp(f"settings{scale.replace('.', '')}")),
            }
            driver = subprocess.Popen(
                [sys.executable, str(Path(__file__).with_name("real_mouse_driver.py"))], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            started.append((scale, screen, driver))
        out = {}
        for scale, _screen, driver in started:
            text = driver.communicate(timeout=240)[0]
            cases = [json.loads(line[5:]) for line in text.splitlines() if line.startswith("CASE ")]
            assert "DONE" in text.splitlines(), f"at {scale}x it stopped after {cases[-1:]}:\n{text[-3000:]}"
            out[scale] = {case.pop("name"): case for case in cases}
        return out
    finally:
        for _scale, screen, driver in started:
            driver.kill()
            screen.kill()
            screen.wait()


@pytest.fixture(params=SCALES)
def picked(request, runs):
    return runs[request.param]


def test_the_screens_were_really_scaled(runs):
    assert [runs[s]["scale"]["ratio"] for s in SCALES] == [1.0, 1.45]


@pytest.mark.parametrize("direction", ["top", "iso"])
@pytest.mark.parametrize("size", [2.0, 3.2, 6.5])
def test_inside_a_hole_is_the_hole_and_at_its_rim_the_rim(picked, direction, size):
    hole = {"label": f"Hole, {size:g} mm", "kind": "face", "is": "hole", "size": size}
    rim = {"label": f"Rim of the hole, {size:g} mm", "kind": "edge", "is": "Circle/Arc", "size": size}

    def at(where: str) -> dict:
        return {k: v for k, v in picked[f"{direction} {where}"].items() if k != "at"}

    assert at(f"inside {size}") == hole
    off = at(f"inside {size}, a bit off")
    if direction == "iso" and size == 2.0:  # seven pixels high on the screen: half way to the rim either is right
        assert off in (hole, rim)
    else:
        assert off == hole
    for where in (f"rim {size}", f"rim {size}, a bit outside", f"rim {size}, far side"):
        assert at(where) == rim


@pytest.mark.parametrize("direction", ["top", "iso"])
def test_flat_faces_and_thin_edges(picked, direction):
    def at(where: str) -> tuple:
        case = picked[f"{direction} {where}"]
        return case["kind"], case["is"], case["size"]

    assert at("plate") == ("face", "flat", 0) and at("rod top") == ("face", "flat", 0)
    assert at("plate edge") == at("plate edge, outside") == ("edge", "Line", 50.0)
    assert at("wall edge") == ("edge", "Line", 30.0)
    assert at("rod rim") == ("edge", "Circle/Arc", 8.0)
    if direction == "top":  # turned, the 0.8 mm are three pixels wide
        assert at("wall top") == ("face", "flat", 0)


def test_curved_faces(picked):
    assert (picked["iso rod side"]["is"], picked["iso rod side"]["label"]) == ("rod", "Round side, 8 mm")
    assert (picked["iso rounded corner"]["is"], picked["iso rounded corner"]["label"]) == ("round", "Rounded side, R 5 mm")


def test_the_next_thing_under_the_mouse(picked):
    assert picked["next"] == {"label": "Flat face   2 of 2, Space: next", "choice": [2, 2]}
    assert picked["next, clicked"]["is"] == "flat" and picked["next, clicked"]["at"][2] == 0.0  # the hidden bottom


def test_tools_take_only_what_they_can_use(picked):
    assert picked["sketch wants flat"] == {"lit": None, "label": "Click a flat face"}
    assert picked["sketch on the edge"]["kind"] == "flat" and picked["Esc"]["state"] == "idle"
    assert picked["thread takes the hole"]["is"] == "hole" and picked["thread is on it"]["size"] == "M8"
    assert picked["thread over the plate"] == {"lit": None, "label": "Click the wall of a hole or the side of a rod"}


def test_a_sketch_circle_has_an_inside_and_a_line(picked):
    assert picked["area of the big circle"] == {"label": "Inside of the circle, 40 mm", "filled": True, "selected": 1}
    assert picked["area of the small circle"] == {"label": "Inside of the circle, 4 mm", "filled": True, "selected": 1}
    for size in ("big", "small"):
        case = picked[f"line of the {size} circle"]
        assert case["label"].startswith("Circle ") and case["selected"] == 1
    assert picked["nothing"] == {"label": "", "filled": False, "selected": 0}
