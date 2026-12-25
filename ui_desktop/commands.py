"""Every command of the program in one table: its name, one plain sentence, words people search for, its shortcut and where it works.

The menus, the tip cards, the search box and the list of shortcuts all read it, so they always say the same. The sketch commands take
their name and sentence from ``cad_core/sketch/commands.py``. No windows here: ``ui_desktop/tips.py`` shows it.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from cad_core.sketch.commands import SKETCH_COMMANDS

PART, SKETCH, BOTH = "part", "sketch", "both"
WHERE_WORDS = {PART: "Part", SKETCH: "Sketch", BOTH: "Everywhere"}


@dataclass(frozen=True, slots=True)
class Command:
    id: str
    name: str
    sentence: str
    words: str  # what else people call it, for the search
    where: str
    key: str = ""  # the shortcut it starts with
    picture: str = ""  # in ``tip_pictures.py`` / ``icons.py``


def key_words(key: str) -> str:
    """A shortcut as it is written on most keyboards."""
    head, plus, last = key.rpartition("+") if not key.endswith("+") else ("", "", key)
    return head + plus + {"Return": "Enter", "Del": "Delete", "PgUp": "Page Up", "PgDown": "Page Down"}.get(last, last)


def _sketch(key: str, shortcut: str, words: str) -> Command:
    info = SKETCH_COMMANDS[key]
    return Command(f"sketch.{key}", info.name, info.howto, words, SKETCH, info.shortcut or shortcut, key)


COMMANDS: dict[str, Command] = {c.id: c for c in (
    # Make a sketch
    Command("sketch_xy", "Sketch Top (XY)", "Draw on the flat ground plane, seen from the top.", "new sketch, draw, start drawing, ground", PART, "Ctrl+1", "sketch"),
    Command("sketch_xz", "Sketch Front (XZ)", "Draw on the upright plane you see from the front.", "new sketch, draw, start drawing", PART, "Ctrl+2", "sketch"),
    Command("sketch_yz", "Sketch Side (YZ)", "Draw on the upright plane you see from the side.", "new sketch, draw, start drawing", PART, "Ctrl+3", "sketch"),
    Command("sketch_face", "Sketch on Face", "Click a flat face of the part and draw on it.", "draw on the part, on a surface", PART, "Ctrl+4", "sketch_face"),
    Command("sketch_offset_plane", "Sketch on Offset Plane", "Draw on the plane you made with Offset Plane.", "draw on a work plane", PART, "Ctrl+5", "sketch"),
    # Shape the part
    Command("extrude", "Extrude", "Give a sketch thickness: pull it up into a solid, or push it in to cut.", "pull, push, raise, thickness, height, make 3d, pad", PART, "E", "extrude"),
    Command("cut", "Cut", "Push a sketch into the part and take that shape away.", "cut a shape, pocket, take away, remove material, opening, slot, notch", PART, "X", "cut"),
    Command("revolve", "Revolve", "Spin a sketch around a line to make a round part.", "turn, spin, lathe, rotate a sketch, wheel, bottle", PART, "R", "revolve"),
    Command("hole", "Hole", "Click a flat face and put screw holes in it.", "drill, screw, bolt, bore, m3, m4, countersink, counterbore", PART, "H", "hole"),
    Command("fillet", "Fillet", "Round the edges you click.", "round the corners, round edges, radius, soften, smooth, blend", PART, "F", "solid_fillet"),
    Command("chamfer", "Chamfer", "Cut the edges you click at a slant.", "bevel, slanted edge, cut the corners, 45 degrees, break the edge", PART, "C", "solid_chamfer"),
    Command("mirror", "Mirror", "Copy a step to the other side of a plane.", "flip, reflect, symmetric copy, other side", PART, "Shift+M", "mirror_body"),
    Command("linear_pattern", "Linear Pattern", "Repeat a step in a row with even spacing.", "copy in a row, repeat, array, duplicate, several holes", PART, "P", "linear_pattern_body"),
    Command("circular_pattern", "Circular Pattern", "Repeat a step in a circle around an axis.", "copy around, repeat in a circle, array, bolt circle", PART, "Shift+P", "circular_pattern_body"),
    Command("shell", "Shell", "Hollow the part out and leave walls as thick as you type.", "hollow, empty, wall thickness, box, case, thin walls", PART, "S", "shell"),
    Command("plane", "Offset Plane", "Make a plane at a distance from a face, to draw on.", "work plane, parallel plane, datum, height", PART, "O", "plane"),
    Command("text", "Text", "Put letters on a flat face, raised or cut in.", "letters, write, engrave, emboss, label, name, font", PART, "T", "text"),
    Command("thread", "Thread", "Turn a round hole or rod into a screw thread you can print.", "screw, bolt, nut, tap, winding, m8", PART, "Shift+T", "thread"),
    Command("move", "Move / Rotate", "Shift or turn the part by the numbers you type.", "shift, turn the part, translate, position, slide, tilt", PART, "M", "move"),
    # Look and measure
    Command("measure", "Measure", "Click one or two things to read their size or distance.", "distance, length, how big, how far, angle, ruler, diameter", PART, "I", "measure"),
    Command("rebuild", "Rebuild All", "Work every step out again from the start.", "refresh, update, recalculate", PART, "F5", "body"),
    # Print
    Command("lay_flat", "Lay Flat", "Click the face the part stands on when it is printed.", "print side, orientation, put down, stand on, bottom, place on bed", PART, "L", "lay_flat"),
    Command("as_drawn", "Stand as Drawn", "Print the part standing the way it is drawn.", "reset lay flat, undo orientation", PART, "Shift+L", "as_drawn"),
    Command("on_bed", "Show on the Printer Bed", "See the part as it stands on your printer.", "build plate, printer, platform", PART, "B", "bed"),
    Command("print_check", "Check for Printing", "Find thin walls, steep overhangs and other print problems.", "overhang, support, thin wall, problems, printable, too big, my printer, nozzle, Bambu Lab, Prusa, Creality, Elegoo, Anycubic", PART, "Ctrl+P", "print_check"),
    Command("check_export", "Check the Export File", "Make sure the file for the slicer has no gaps.", "watertight, mesh, validate, stl errors", PART, "Ctrl+Shift+P", "mesh_check"),
    Command("export_3mf", "Export 3MF", "Save the part for your slicer, in mm.", "slicer, bambu, print file, send to printer", PART, "Ctrl+E", "export"),
    Command("export_stl", "Export STL", "Save the part as an STL file for any slicer.", "slicer, print file, mesh", PART, "Ctrl+Shift+E", "export"),
    Command("export_step", "Export STEP", "Save the part for another CAD program.", "cad file, fusion, share, exchange", PART, "Ctrl+Alt+E", "export"),
    # Files
    Command("new", "New Empty Part", "Start again with nothing.", "blank, clear, start over", PART, "Ctrl+N", "new"),
    Command("open", "Open Project", "Open a part you saved.", "load, file", PART, "Ctrl+O", "open"),
    Command("save", "Save Project", "Keep the part with all its steps in a file.", "store, keep, file", PART, "Ctrl+S", "save"),
    Command("sample_bracket", "Load Sample: Mounting Bracket", "Open a finished bracket to look at.", "example, demo", PART, "Ctrl+Alt+1", "open"),
    Command("sample_pulley", "Load Sample: Flanged Pulley", "Open a finished pulley to look at.", "example, demo, wheel", PART, "Ctrl+Alt+2", "open"),
    Command("drawing_studio", "Drawing Studio (AI)", "Turn a drawing into a part, read on your own computer.", "photo, picture, scan, read a drawing", PART, "Ctrl+Shift+I", "studio"),
    Command("import_sketch", "Import Paper Sketch", "Read a sketch on paper without AI.", "photo, picture, scan, drawing", PART, "Ctrl+I", "photo"),
    Command("exit", "Exit", "Close the program.", "quit, leave, close", BOTH, "Ctrl+Q", "cancel"),
    # Everywhere
    Command("undo", "Undo", "Take the last change back.", "back, revert, mistake", BOTH, "Ctrl+Z", "undo"),
    Command("redo", "Redo", "Do again what you took back.", "forward, again", BOTH, "Ctrl+Y", "redo"),
    Command("settings", "Settings", "Choose how the mouse moves the view, and switch the AI helper on or off.", "mouse, ai helper, assistant, type a sentence, preferences, options, blender, fusion, bambu, wheel", BOTH, "Ctrl+,", "settings"),
    Command("ai_settings", "Drawing Ingest and Local AI Settings", "Turn the AI that reads drawings on or off.", "ai, model, preferences, options", BOTH, "Ctrl+Shift+,", "studio"),
    Command("view_iso", "View from the Corner", "See the part from a corner, with three sides at once.", "iso, isometric, 3d view, home", BOTH, "Alt+1", "body"),
    Command("view_front", "View from the Front", "Look straight at the front.", "front view", BOTH, "Alt+2", "view"),
    Command("view_top", "View from the Top", "Look straight down.", "top view, above, plan", BOTH, "Alt+3", "view"),
    Command("view_right", "View from the Right", "Look straight at the right side.", "side view, right view", BOTH, "Alt+4", "view"),
    Command("fit", "Show the Whole Part", "Move the view so that everything is in it.", "fit, zoom all, lost, find the part, center", BOTH, "Home", "fit"),
    Command("show_bodies", "Show Bodies While Sketching", "See the part, dimmed, behind the sketch.", "hide the part, visible", BOTH, "Ctrl+B", "body"),
    Command("panel_history", "Panel: Feature History", "Show or hide the list of steps.", "steps, tree, dock, delete a step, rename a step", BOTH, "Ctrl+Shift+1", "panel"),
    Command("panel_inspector", "Panel: Inspector", "Show or hide the sizes of what you clicked.", "properties, dock", BOTH, "Ctrl+Shift+2", "panel"),
    Command("panel_sizes", "Panel: Sizes", "Show or hide the table of all sizes.", "parameters, variables, names, dimensions, dock", BOTH, "Ctrl+Shift+3", "panel"),
    Command("panel_printing", "Panel: Printing", "Show or hide the print checks and the printer.", "printer, nozzle, dock", BOTH, "Ctrl+Shift+4", "panel"),
    Command("panel_sketch", "Panel: Sketch", "Show or hide the sizes of the open sketch.", "dock", SKETCH, "Ctrl+Shift+5", "panel"),
    Command("tools_on_top", "Tools on Top", "Put the tools in a strip across the top instead of down the left side.", "layout, ribbon, toolbar, strip, left side", BOTH, "Ctrl+Shift+6", "panel"),
    Command("reset_layout", "Reset Layout", "Put all panels back where they started.", "panels, windows, lost, dock", BOTH, "Ctrl+Shift+0", "panel"),
    Command("next_thing", "Next Thing Under the Mouse", "When several things overlap, light up the next one.", "behind, cycle, hidden, overlap, select other", BOTH, "Space", "select"),
    Command("find", "Find a Tool", "Type what you want to do and pick the tool.", "search, help, where is", BOTH, "Ctrl+F", "find"),
    Command("shortcuts", "Keyboard Shortcuts", "See every key, and change the ones you do not like.", "keys, hotkeys, help", BOTH, "F1", "keys"),
    Command("quick_tips", "Quick Tips", "Show the short help for sketching.", "help, beginner, tutorial", BOTH, "Shift+F1", "keys"),
    # In a sketch: one letter draws or changes, Shift and a letter ties things together
    _sketch("line", "", "straight, segment"),
    _sketch("polyline", "", "chain, connected lines, outline"),
    _sketch("rectangle", "", "box, square"),
    _sketch("center_rectangle", "B", "box, square, from the middle"),
    _sketch("circle", "", "round, hole, ring"),
    _sketch("arc", "", "curve, bow, part of a circle"),
    _sketch("polygon", "G", "hexagon, triangle, nut, many sides"),
    _sketch("ellipse", "E", "oval"),
    _sketch("spline", "S", "free curve, smooth curve"),
    _sketch("slot", "J", "long hole, oblong"),
    _sketch("trim", "", "cut, delete a piece, remove"),
    _sketch("extend", "Y", "make longer, reach"),
    _sketch("fillet", "F", "round the corners, radius"),
    _sketch("chamfer", "K", "bevel, cut the corner"),
    _sketch("offset", "", "parallel copy, outline, border, wall"),
    _sketch("mirror", "M", "flip, reflect, other side"),
    _sketch("construction", "", "helper line, reference, dashed, guide"),
    _sketch("linear_pattern", "I", "copy in a row, repeat, array"),
    _sketch("circular_pattern", "U", "copy around, repeat in a circle, array"),
    _sketch("coincident", "Shift+C", "join, connect, touch, same point"),
    _sketch("horizontal", "Shift+H", "level, straight, flat"),
    _sketch("vertical", "Shift+V", "upright, straight"),
    _sketch("parallel", "Shift+P", "same direction"),
    _sketch("perpendicular", "Shift+R", "right angle, 90 degrees, square to"),
    _sketch("tangent", "Shift+T", "touch smoothly, smooth join"),
    _sketch("equal", "Shift+E", "same size, same length"),
    _sketch("concentric", "Shift+O", "same center, ring"),
    _sketch("midpoint", "Shift+M", "middle, center of a line"),
    _sketch("fix", "Shift+F", "lock, pin, hold"),
    _sketch("symmetric", "Shift+S", "same on both sides"),
    _sketch("dimension", "", "size, length, set the size, measure, exact, number"),
    _sketch("select", "", "pick, choose, move, drag"),
    _sketch("look_at", "", "straight view, turn the view flat"),
    _sketch("grid_snap", "Q", "grid, magnet"),
    _sketch("delete", "Del", "remove, erase"),
    _sketch("finish", "Ctrl+Return", "done, close, leave the sketch, back to 3d"),
    _sketch("cancel", "Ctrl+Shift+Del", "throw away, discard"),
)}
#: The names on the buttons of the sketch tools are short; these say more in the lists
COMMANDS["sketch.center_rectangle"] = Command(
    "sketch.center_rectangle", "Center Rectangle", SKETCH_COMMANDS["center_rectangle"].howto, COMMANDS["sketch.center_rectangle"].words, SKETCH, "B", "center_rectangle")

#: What cannot be changed: (key, what it does, where)
FIXED_KEYS: tuple[tuple[str, str, str], ...] = (
    ("Enter", "OK in a tool; in a sketch: place the point, finish a spline, end a polyline", BOTH),
    ("Esc", "Cancel the tool or the shape in progress, then back to Select", BOTH),
    ("Shift + next key", "Back to the thing before it (the next key is Space at first)", BOTH),
    ("Right-click", "On the part: a list of everything under the mouse. In a sketch: what fits the selection", BOTH),
    ("Double-click middle button", "Show the whole part", BOTH),
    ("Tab / Shift+Tab", "Next / previous size while drawing", SKETCH),
    ("0-9 . - /", "Type a size while drawing, for example 25 or 1/2", SKETCH),
    ("Backspace", "Take back a typed digit", SKETCH),
    ("+ / - or wheel", "Polygon: more or fewer sides while drawing it", SKETCH),
    ("Hold Shift", "Keep the line level or upright", SKETCH),
    ("Hold Ctrl", "No snapping; with a click: add to the selection", SKETCH),
    ("Drag", "On a line: move it. On empty space: select with a box (to the right: only what is fully inside)", SKETCH),
    ("Double-click a size", "Change it in place", SKETCH),
)
#: (key, what it does) of every row of Help > Keyboard Shortcuts, with the keys as they are at first
SHORTCUT_ROWS: tuple[tuple[str, str], ...] = tuple((key_words(c.key), c.name) for c in COMMANDS.values()) + tuple(f[:2] for f in FIXED_KEYS)
_TAKEN_IN_SKETCH = {"Return", "Enter", "Esc", "Tab", "Shift+Tab", "Backspace", ".", "-", "/", "+", "=", *"0123456789"}
_TAKEN = {"Return", "Enter", "Esc", "Ctrl+Shift+Z"}
_MENU_KEYS = {"Alt+F": "File", "Alt+E": "Edit", "Alt+M": "Model", "Alt+S": "Sketch", "Alt+O": "Solid", "Alt+H": "Help", "Alt+V": "View", "Alt+T": "Tools"}


def meet(a: str, b: str) -> bool:
    """Can two commands be used at the same time?"""
    return a == b or BOTH in (a, b)


def _listens(command: str, key: str) -> set[str]:
    """The keys a command uses up: "next" goes back with Shift."""
    if not key:
        return set()
    return {key, f"Shift+{key}"} if command == "next_thing" and "Shift+" not in key else {key}


class Keymap:
    """The shortcuts as they are now. ``settings`` is a ``QSettings`` (or anything with value / setValue / remove)."""

    def __init__(self, settings) -> None:
        self._settings = settings
        saved = {c: settings.value(f"shortcuts/{c}") for c in COMMANDS}
        self._chosen = {c: str(key) for c, key in saved.items() if key is not None}  # by the user

    def key(self, command: str) -> str:
        """``"Ctrl+E"``; "" when it has none. A key the user gave to another command is not taken from it: that happens when a new version
        of the program comes with a new command."""
        if command in self._chosen:
            return self._chosen[command]
        first = COMMANDS[command]
        mine = _listens(command, first.key)
        taken = any(c != command and meet(COMMANDS[c].where, first.where) and mine & _listens(c, key) for c, key in self._chosen.items())
        return "" if taken else first.key

    def is_changed(self, command: str) -> bool:
        return self.key(command) != COMMANDS[command].key

    def users(self, key: str, command: str) -> list[Command]:
        """The other commands that listen to ``key`` where ``command`` works."""
        where, mine = COMMANDS[command].where, _listens(command, key)
        return [c for c in COMMANDS.values() if c.id != command and meet(c.where, where) and mine & _listens(c.id, self.key(c.id))]

    def refusal(self, key: str, command: str) -> str:
        """Why ``key`` cannot be a shortcut of ``command``; "" when it can."""
        where = COMMANDS[command].where
        if key in _TAKEN or (key in _TAKEN_IN_SKETCH and where != PART):
            return f"{key} always does the same and cannot be used for something else."
        if key in _MENU_KEYS:
            return f"{key} opens the {_MENU_KEYS[key]} menu."
        return ""

    def set(self, command: str, key: str) -> None:
        """Give ``command`` this key. Commands that had it lose it."""
        for other in self.users(key, command):
            self._save(other.id, "")
        self._save(command, key)

    def reset(self, command: str) -> None:
        """Back to the key it started with, taken from whoever has it now."""
        self.set(command, COMMANDS[command].key)

    def reset_all(self) -> None:
        for command in COMMANDS:
            self._settings.remove(f"shortcuts/{command}")
        self._chosen = {}

    def _save(self, command: str, key: str) -> None:
        if key == COMMANDS[command].key:
            self._chosen.pop(command, None)
            self._settings.remove(f"shortcuts/{command}")
        else:
            self._chosen[command] = key
            self._settings.setValue(f"shortcuts/{command}", key)

    def command_for(self, key: str, where: str) -> str | None:
        return next((c.id for c in COMMANDS.values() if key and meet(c.where, where) and self.key(c.id) == key), None)


# -- finding a tool by plain words -------------------------------------------------------------------------------------

_SMALL_WORDS = set("a an the of to in on my with and for it into i want how do make this that is some".split())
#: They help to choose between tools, but a tool that only fits these is not meant, and one without them still is
_WEAK_WORDS = set("draw add cut change set create new put get use do part shape thing tool piece one two".split())


def _stem(word: str) -> str:
    for end in ("ing", "ed", "es", "s"):
        if word.endswith(end) and len(word) - len(end) >= 3:
            return word[: -len(end)]
    return word


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _match(word: str, among: Iterable[str], nearly: bool) -> float:
    """1: one of them, 0.7: the start of one, 0.4: nearly one (a typing mistake), 0: none."""
    best = 0.0
    for other in among:
        if other == word or _stem(other) == _stem(word):
            return 1.0
        if len(word) > 1 and other.startswith(word):
            best = max(best, 0.7)
        elif nearly and len(word) > 3 and best < 0.4 and difflib.SequenceMatcher(None, word, other).ratio() >= 0.8:
            best = 0.4
    return best


def find(text: str, ready: Callable[[str], bool] = lambda _id: True, limit: int = 8) -> list[Command]:
    """The commands that fit what was typed, the best first; ``ready``: can it be used right now? (Comes first when both fit.)"""
    asked = [w for w in _tokens(text) if w not in _SMALL_WORDS] or _tokens(text)
    if not asked:
        return []
    for nearly, share in ((False, 0.5), (True, 0.5), (False, 0.0)):  # as it was typed; with a typing mistake; any word of it
        if found := _ranked(asked, ready, nearly, share):
            return found[:limit]
    return []


def _ranked(asked: list[str], ready: Callable[[str], bool], nearly: bool, share: float) -> list[Command]:
    """``nearly``: also words with a typing mistake. ``share``: more than this part of the words that count has to fit."""
    counts = [w not in _WEAK_WORDS for w in asked]
    if not any(counts):
        counts = [True] * len(asked)
    found: list[tuple[float, int, Command]] = []
    for at, c in enumerate(COMMANDS.values()):
        name, more, sentence = _tokens(c.name), _tokens(c.words), _tokens(c.sentence)
        points = [max(10 * _match(w, name, nearly), 7 * _match(w, more, nearly), 3 * _match(w, sentence, nearly)) for w in asked]
        fits = sum(p > 0 for p, matters in zip(points, counts, strict=True) if matters)
        if fits == 0 or fits <= share * sum(counts):
            continue
        score = sum(p if matters else 0.2 * p for p, matters in zip(points, counts, strict=True)) / sum(counts) + (3.0 if len(asked) > 1 and " ".join(asked) in " ".join(w for w in more if w not in _SMALL_WORDS) else 0.0)
        named = [w for w, matters in zip(asked, counts, strict=True) if matters]
        score += (2.0 if name[: len(named)] == named else 0.0) + (1.5 if ready(c.id) else 0.0)
        found.append((-score, at, c))
    return [c for _score, _at, c in sorted(found, key=lambda f: f[:2])]
