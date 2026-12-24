"""Which mouse drag moves the view: the presets the user can pick in Settings. No Qt widgets, no VTK.

A preset says what a drag with a button does ("orbit", "pan" or "zoom"), with and without Shift and Ctrl. The wheel zooms and a double
click with the middle button shows the whole part in all of them. While sketching the view stays square to the sketch, so a drag that
turns the view shifts it there.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

LEFT, MIDDLE, RIGHT = "left", "middle", "right"
ORBIT, PAN, ZOOM = "orbit", "pan", "zoom"


@dataclass(frozen=True, slots=True)
class MousePreset:
    key: str
    name: str
    moves: Mapping[tuple[str, bool, bool], str]  # (button, Shift, Ctrl) -> what a drag does
    turn: str  # in words, for the bottom bar and the settings
    shift: str

    def drag(self, button: str, shift: bool, ctrl: bool) -> str | None:
        """What a drag does, or None when it leaves the view alone."""
        return self.moves.get((button, shift, ctrl))


PRESETS: dict[str, MousePreset] = {
    p.key: p
    for p in (
        MousePreset(
            "bambu", "Bambu Studio",
            {
                (LEFT, False, False): ORBIT, (LEFT, True, False): PAN, (RIGHT, False, False): PAN, (RIGHT, True, False): PAN,
                (MIDDLE, False, False): PAN, (MIDDLE, True, False): PAN, (MIDDLE, False, True): ZOOM,
            },
            "Drag", "Right-drag",
        ),
        MousePreset(
            "fusion", "Fusion",
            {(MIDDLE, False, False): PAN, (MIDDLE, True, False): ORBIT, (MIDDLE, True, True): ZOOM},
            "Shift + middle-drag", "Middle-drag",
        ),
        MousePreset(
            "blender", "Blender",
            {(MIDDLE, False, False): ORBIT, (MIDDLE, True, False): PAN, (MIDDLE, False, True): ZOOM},
            "Middle-drag", "Shift + middle-drag",
        ),
    )
}
DEFAULT = "bambu"

#: Names in the settings
PRESET_KEY = "view/mouse"
REVERSE_KEY = "view/wheel_reversed"


def preset(key: object) -> MousePreset:
    return PRESETS.get(str(key), PRESETS[DEFAULT])
