"""Run by ``test_real_mouse.py`` in a virtual screen: opens the main window, moves the real mouse and clicks, prints what was picked.

Every aim is a point on the part plus a miss of a few pixels (at 1.0x), as a hand would. Prints one JSON line per case.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QPoint  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from cad_core import Length, PartDocument  # noqa: E402
from cad_core.modeling.features import EdgeSelector, ExtrudeFeature, FilletFeature, OperationType, SketchFeature  # noqa: E402
from cad_core.modeling.planes import SketchPlane  # noqa: E402
from cad_core.sketch.picking import world_to_display  # noqa: E402
from cad_core.sketch.solver import Sketch  # noqa: E402


def part() -> PartDocument:
    """A plate with holes of 2, 3.2 and 6.5 mm, a wall 0.8 mm thick, a rod of 8 mm, and its upright corners rounded."""
    doc = PartDocument("Picking")

    def solid(name: str, z: float, height: float, draw, operation: OperationType) -> None:
        sketch = Sketch()
        draw(sketch)
        doc.add_feature(SketchFeature(f"sk_{name}", f"{name} sketch", SketchPlane.XY(z), sketch))
        doc.add_feature(ExtrudeFeature(f"ext_{name}", name, f"sk_{name}", Length.from_mm(height), operation=operation))

    def box(x: float, y: float, w: float, h: float):
        def draw(s: Sketch) -> None:
            s.add_rectangle(x, y, w, h)
        return draw

    def circles(*all_of: tuple[float, float, float]):
        def draw(s: Sketch) -> None:
            for x, y, d in all_of:
                s.add_circle(s.add_point(x, y), d / 2)
        return draw

    solid("Plate", 0.0, 6.0, box(0, 0, 60, 40), OperationType.NEW_BODY)
    doc.add_feature(FilletFeature("fillet", "Corners", Length.from_mm(5.0), EdgeSelector.VERTICAL_EDGES))
    solid("Holes", 0.0, 6.0, circles((10, 10, 2.0), (20, 10, 3.2), (32, 10, 6.5)), OperationType.CUT)
    solid("Wall", 6.0, 10.0, box(8, 30, 30, 0.8), OperationType.ADD)
    solid("Rod", 6.0, 12.0, circles((48, 25, 8.0)), OperationType.ADD)
    return doc


class Hand:
    def __init__(self, window) -> None:
        self.window, self.view = window, window.viewport
        self.ratio = self.view._pixel_ratio()
        self.picked: list = []
        self.view.entity_selected.connect(self.picked.append)

    def wait(self, until=lambda: False, seconds: float = 0.12) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end and not until():
            QApplication.processEvents()
            time.sleep(0.002)

    def run(self, *words) -> None:
        subprocess.run(["xdotool", *map(str, words)], check=True)

    def goto(self, x: float, y: float) -> None:
        """To display pixel (x, y) of the view: the real screen counts from the top."""
        corner = self.view.vtk_widget.mapToGlobal(QPoint(0, 0))
        height = self.view.vtk_widget.height()
        self.view.mouse_at = None  # wait for this move, not for the last one
        at = round(corner.x() * self.ratio + x), round((corner.y() + height) * self.ratio - 1 - y)
        self.run("mousemove", *at)
        self.wait(lambda: self.view.mouse_at is not None and math.dist(self.view.mouse_at, (x, y)) < 3 and not self.view._hover_timer.isActive(), 10.0)  # (long: the computer may be busy)

    def aim(self, point, miss=(0, 0)) -> tuple[float, float]:
        x, y = world_to_display(self.view.camera_state(), point)
        return x + miss[0] * self.ratio, y + miss[1] * self.ratio

    def click(self, button: int = 1) -> None:
        n = len(self.picked)
        self.run("click", button)
        self.wait(lambda: len(self.picked) > n, 10.0)

    def pick(self, point, miss=(0, 0)) -> dict:
        self.goto(*self.aim(point, miss))
        label = self.window.hover_tip.text() if self.window.hover_tip.isVisible() else ""
        self.click()
        return {"label": label, **self.what()}

    def what(self) -> dict:
        sel, facts = self.picked[-1], self.window._shape_facts()
        if sel.kind == "face":
            face = facts.face(sel.entity_id)
            return {"kind": "face", "is": face.kind, "size": round(2 * (face.radius_mm or 0), 3), "at": [round(c, 2) for c in sel.world_mm]}
        if sel.kind == "edge":
            edge = facts.edge(sel.entity_id)
            return {"kind": "edge", "is": edge.curve_type, "size": round(2 * edge.radius_mm if edge.radius_mm else edge.length_mm, 3)}
        return {"kind": sel.kind}


def main() -> None:
    from ui_desktop.app import create_application
    from ui_desktop.main_window import CadMainWindow

    app = create_application([])
    window = CadMainWindow()
    window.setGeometry(0, 0, 1240, 860)
    window.load_document(part())
    window.show()
    hand = Hand(window)
    hand.wait(seconds=0.6)
    view = window.viewport

    begun = time.monotonic()

    def say(name: str, **found) -> None:
        print("CASE " + json.dumps({"name": name, **found}), flush=True)
        if "-t" in sys.argv:
            print(round(time.monotonic() - begun, 2))

    say("scale", ratio=hand.ratio)
    top = 6.0
    for direction in ("top", "iso"):
        view.set_view_preset(direction, glide=False)
        view.fit_all(glide=False)
        hand.wait(seconds=0.1)
        for x, d in ((10, 2.0), (20, 3.2), (32, 6.5)):
            r = d / 2
            say(f"{direction} inside {d}", **hand.pick((x, 10, top)))
            say(f"{direction} inside {d}, a bit off", **hand.pick((x, 10, top), (2, -1)))
            say(f"{direction} rim {d}", **hand.pick((x + r, 10, top)))
            say(f"{direction} rim {d}, a bit outside", **hand.pick((x + r, 10, top), (3, 0)))
            say(f"{direction} rim {d}, far side", **hand.pick((x, 10 + r, top), (0, 2)))
        say(f"{direction} plate", **hand.pick((26, 20, top)))
        say(f"{direction} plate edge", **hand.pick((30, 0, top), (0, 4)))
        say(f"{direction} plate edge, outside", **hand.pick((30, 0, 6 if direction == "top" else 0), (0, -5)))
        say(f"{direction} wall top", **hand.pick((20, 30.4, 16)))
        say(f"{direction} wall edge", **hand.pick((20, 30.0, 16), (0, -1)))
        say(f"{direction} rod top", **hand.pick((48, 25, 18)))
        say(f"{direction} rod rim", **hand.pick((48 + 4 * math.cos(-0.6), 25 + 4 * math.sin(-0.6), 18), (2, -1)))
    say("iso rod side", **hand.pick((48 + 4 * math.cos(-0.8), 25 + 4 * math.sin(-0.8), 12)))
    say("iso rounded corner", **hand.pick((60 - 5 + 5 * math.cos(-0.8), 5 + 5 * math.sin(-0.8), 3)))
    # things on top of each other: the next one with the key, then the click takes that one
    hand.goto(*hand.aim((26, 20, top)))
    hand.run("key", "space")
    hand.wait(lambda: view.choice() is not None, 1.0)
    say("next", label=window.hover_tip.text(), choice=view.choice())
    hand.click()
    say("next, clicked", **hand.what())
    # tools take only what they can use
    window.start_sketch_on_face()
    hand.goto(*hand.aim((48 + 4 * math.cos(-0.8), 25 + 4 * math.sin(-0.8), 12)))
    say("sketch wants flat", lit=view.hover_face, label=window.hover_tip.text())
    hand.goto(*hand.aim((60, 20, top), (1, 0)))
    face = view.hover_face
    say("sketch on the edge", kind=window._shape_facts().face(face).kind if face is not None else None)
    hand.run("key", "Escape")
    hand.wait(lambda: window.sketch_state == "idle", 1.0)
    say("Esc", state=window.sketch_state)
    window.start_tool("thread")
    say("thread takes the hole", **hand.pick((32, 10, top)))
    say("thread is on it", size=window.tool_session.feature.size)
    hand.goto(*hand.aim((26, 20, top)))
    say("thread over the plate", lit=view.hover_face, label=window.hover_tip.text())
    window.cancel_tool()
    # a sketch: inside the circle is its area, on the line the line
    window.start_sketch_on_plane("XY")
    session = window.sketch_session
    from cad_core.sketch.editor import ClickInfo

    for x, y, r in ((0.0, 0.0, 20.0), (0.0, 30.0, 2.0)):
        session.add_shape("circle", [ClickInfo((x, y)), ClickInfo((x + r, y))], {})
    window._refresh_sketch_view()
    hand.wait(lambda: not view.gliding, 1.0)
    hand.wait(seconds=0.1)

    def in_sketch(u: float, v: float, miss=(0, 0)) -> dict:
        x, y = window.display_point_for_uv(u, v)
        x, y = x + miss[0] * hand.ratio, y + miss[1] * hand.ratio
        corner = view.vtk_widget.mapToGlobal(QPoint(0, 0))
        hand.run("mousemove", round(corner.x() * hand.ratio + x), round((corner.y() + view.vtk_widget.height()) * hand.ratio - 1 - y))
        hand.wait(seconds=0.1)
        label = window.hover_tip.text() if window.hover_tip.isVisible() else ""
        hand.run("click", 1)
        hand.wait(seconds=0.1)
        filled = bool(window.sketch_overlay.area.actor.GetVisibility())
        return {"label": label, "filled": filled, "selected": len(window.sketch_selection)}

    say("area of the big circle", **in_sketch(8, 9))
    say("line of the big circle", **in_sketch(20, 0, (4, 0)))
    say("area of the small circle", **in_sketch(0, 30, (3, 1)))
    say("line of the small circle", **in_sketch(2, 30, (2, 0)))
    say("nothing", **in_sketch(-24, 8))
    print("DONE", flush=True)
    app.quit()
    sys.stdout.flush()
    import os

    os._exit(0)


if __name__ == "__main__":
    main()
