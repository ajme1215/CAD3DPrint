"""The printers of the user, kept on this computer (``QSettings``) and never in a project.

Every printer has an entry of its own, which is read again before it is changed, so two open windows of the program do not wipe out what
the other one saved. (A printer that is in use here and was deleted there is back when it is changed here.) A key says which one
is meant: ``custom`` (any size), ``my_...`` (named by the user) or the key of a printer in ``print_export.printers.CATALOG``. Of those only
the nozzle and the limits are saved: the size always comes from the list.
"""

from __future__ import annotations

import dataclasses
import json
import math
import uuid

from PySide6.QtCore import QSettings

from print_export.print_checks import Limits
from print_export.printers import CATALOG, Setup, by_key

CUSTOM = "custom"
CUSTOM_NAME = "Custom size"
_MINE = "my_"
_GROUP = "printers/"
_OLD = "print_checks/"  # the limits as they were saved before there was a list of printers
_NAME_LENGTH = 40
#: The smallest and largest value of each. A size typed in the wrong unit is no wall limit, and one would take a lot of memory
RANGES = {
    "x_mm": (0.1, 2000.0), "y_mm": (0.1, 2000.0), "z_mm": (0.1, 2000.0), "nozzle_mm": (0.1, 2.0), "wall_mm": (0.1, 5.0), "hole_mm": (0.1, 10.0),
    "overhang_deg": (1.0, 89.0),
}
_SIZE = ("x_mm", "y_mm", "z_mm")


def _number(value: object, name: str) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    low, high = RANGES[name]
    return number if math.isfinite(number) and low <= number <= high else None


def _old_custom(settings: QSettings) -> Setup:
    """What was typed into the boxes before there was a list; a common value for each that is missing or damaged."""
    common = Limits()
    names = {
        "x_mm": "bed_x_mm", "y_mm": "bed_y_mm", "z_mm": "bed_z_mm", "wall_mm": "wall_mm", "hole_mm": "hole_mm", "overhang_deg": "overhang_deg",
    }
    values = {}
    for new, old in names.items():
        value = _number(settings.value(_OLD + old), new)
        values[new] = getattr(common, old) if value is None else value
    return Setup(CUSTOM_NAME, **values)


class PrinterStore:
    def __init__(self, settings: QSettings) -> None:
        self._settings = settings
        self._setups: dict[str, Setup] = {}
        self.default = self.chosen = ""
        self._read_all()
        self.chosen = self.default or self._known(settings.value(_GROUP + "chosen")) or CUSTOM

    def _read_all(self) -> None:
        """What is saved now. The chosen printer stays, also when another window deleted it."""
        self._settings.sync()
        kept = {k: v for k, v in self._setups.items() if k == self.chosen}
        self._setups = {CUSTOM: _old_custom(self._settings), **kept}
        for path in self._settings.allKeys():
            key = path.removeprefix(_GROUP)
            if path != key and key not in ("chosen", "default"):
                setup = self._read(key)
                if setup is not None:
                    self._setups[key] = setup
        self.default = self._known(self._settings.value(_GROUP + "default"))

    def _known(self, key: object) -> str:
        return str(key) if key and (str(key) in self._setups or by_key(str(key))) else ""

    def _read(self, key: str) -> Setup | None:
        """``None``: nothing that can be used."""
        try:
            data = json.loads(str(self._settings.value(_GROUP + key)))
        except (ValueError, RecursionError):
            return None
        if not isinstance(data, dict):
            return None
        values = {name: _number(data.get(name), name) for name in RANGES}
        good = {name: v for name, v in values.items() if v is not None}
        printer = by_key(key)
        if printer is not None:
            return dataclasses.replace(Setup.for_printer(printer), **{n: v for n, v in good.items() if n not in _SIZE})
        name = str(data.get("name") or "").strip()
        if key.startswith(_MINE):
            if not name or not all(n in good for n in _SIZE):
                return None
        elif key != CUSTOM:
            return None  # a printer that is no longer in the list
        return dataclasses.replace(Setup(name or CUSTOM_NAME), is_round=data.get("is_round") is True, **good)

    def _write(self, key: str) -> None:
        self._settings.setValue(_GROUP + key, json.dumps(dataclasses.asdict(self._setups[key])))
        self._settings.sync()

    def _keep(self, name: str, key: str) -> None:
        self._settings.setValue(_GROUP + name, key)
        self._settings.sync()

    # -- what there is ----------------------------------------------------------------------------------------------

    def setup(self, key: str = "") -> Setup:
        """The printer ``key``, or the chosen one."""
        key = key or self.chosen
        printer = by_key(key)
        return self._setups.get(key) or (Setup.for_printer(printer) if printer else self._setups[CUSTOM])

    def mine(self) -> list[str]:
        """The keys of the user's own printers, by name."""
        return sorted((k for k in self._setups if k.startswith(_MINE)), key=lambda k: self._setups[k].name.casefold())

    @property
    def is_mine(self) -> bool:
        return self.chosen.startswith(_MINE)

    @property
    def is_listed(self) -> bool:
        """One of the makers' printers: its size cannot be changed."""
        return by_key(self.chosen) is not None

    def name_problem(self, name: str, besides: str = "") -> str:
        """Why a printer cannot have that name, or nothing. ``besides``: the printer that gets it."""
        name = name.strip()
        if not name:
            return "Type a name."
        if len(name) > _NAME_LENGTH:
            return f"The name is too long: {_NAME_LENGTH} letters at most."
        taken = {CUSTOM_NAME, *(p.name for p in CATALOG), *(self._setups[k].name for k in self.mine() if k != besides)}
        if name.casefold() in {t.casefold() for t in taken}:
            return "There is a printer with that name already."
        return ""

    # -- changes, each saved at once ----------------------------------------------------------------------------------

    def choose(self, key: str) -> None:
        self._read_all()
        self.chosen = self._known(key) or CUSTOM
        self._keep("chosen", self.chosen)

    def change(self, **values: float | bool) -> None:
        """Another size, nozzle or limit of the chosen printer."""
        self._read_all()
        if self.is_listed:
            values = {n: v for n, v in values.items() if n not in _SIZE and n != "is_round"}
        self._setups[self.chosen] = dataclasses.replace(self.setup(), **values)  # type: ignore[arg-type]
        self._write(self.chosen)

    def add(self, name: str) -> str:
        """The chosen printer as it is now, as one of the user's own, which is chosen then."""
        self._read_all()
        problem = self.name_problem(name)
        if problem:
            raise ValueError(problem)
        key = _MINE + uuid.uuid4().hex[:12]
        self._setups[key] = dataclasses.replace(self.setup(), name=name.strip())
        self._write(key)
        self.choose(key)
        return key

    def rename(self, name: str) -> None:
        self._read_all()
        problem = self.name_problem(name, self.chosen) if self.is_mine else "Only your own printers can be renamed."
        if problem:
            raise ValueError(problem)
        self._setups[self.chosen] = dataclasses.replace(self.setup(), name=name.strip())
        self._write(self.chosen)

    def delete(self) -> None:
        """The chosen printer, which is one of the user's own. Then the default one is chosen, or the custom size."""
        if not self.is_mine:
            raise ValueError("Only your own printers can be deleted.")
        self._read_all()
        key = self.chosen
        del self._setups[key]
        self._settings.remove(_GROUP + key)
        if self.default == key:
            self.set_default(False)
        self.choose(self.default or CUSTOM)

    def set_default(self, on: bool) -> None:
        """The program starts with the chosen printer from now on, or with the one used last."""
        self.default = self.chosen if on else ""
        self._keep("default", self.default)
