"""Printers to choose from by name, and what a nozzle suggests. Only numbers: nothing here is looked up online while the program runs.

Every size is the build volume the maker itself gives, read on the page in ``source`` on 2026-12-24. A model whose size could not be
read on a page or in a manual of its maker is left out (see ``docs/PRINT_TOOLS_PLAN.md`` part 6). Of printers with two nozzles it is
the room for one of them, the one that reaches farther.
"""

from __future__ import annotations

from dataclasses import dataclass

from print_export.print_checks import Limits

NOZZLE_MM = 0.4


@dataclass(frozen=True, slots=True)
class Printer:
    key: str  # stays the same when the name is written another way: it is what gets saved
    maker: str
    model: str
    x_mm: float
    y_mm: float
    z_mm: float
    source: str
    is_round: bool = False  # then ``x_mm`` and ``y_mm`` are both the width of the round bed
    note: str = ""

    @property
    def name(self) -> str:
        return f"{self.maker} {self.model}"


def suggested_wall_mm(nozzle_mm: float) -> float:
    """Two lines side by side."""
    return round(2.0 * nozzle_mm, 3)


def suggested_hole_mm(nozzle_mm: float) -> float:
    """A rule of thumb, not measured: 1.5 mm with the usual 0.4 mm nozzle, and more with a wider line."""
    return round(0.5 + 2.5 * nozzle_mm, 3)


@dataclass(frozen=True, slots=True)
class Setup:
    """A printer as it is used: its room, its nozzle and the limits the user goes by."""

    name: str = ""
    x_mm: float = 220.0
    y_mm: float = 220.0
    z_mm: float = 250.0
    is_round: bool = False
    nozzle_mm: float = NOZZLE_MM
    wall_mm: float = suggested_wall_mm(NOZZLE_MM)
    hole_mm: float = suggested_hole_mm(NOZZLE_MM)
    overhang_deg: float = 45.0

    @classmethod
    def for_printer(cls, p: Printer) -> Setup:
        return cls(p.name, p.x_mm, p.y_mm, p.z_mm, p.is_round)

    def limits(self) -> Limits:
        return Limits(
            self.x_mm, self.x_mm if self.is_round else self.y_mm, self.z_mm, self.wall_mm, self.overhang_deg, self.hole_mm, self.is_round
        )


_BL, _PR = "https://bambulab.com/en/", "https://www.prusa3d.com/product/"
_CR, _CR_ENDER = "https://www.creality.com/", "https://store.creality.com/blogs/all/ender-series-3d-printers-parameter-comparison"
_CR_K2 = _CR + "products/k2-series"
_EL_PDF = "https://download.elegoo.com/06%20FDM%20Printer/02%20ELEGOO%20Neptune%20Series%20Files/"
_EL_CENTAURI = "https://wiki.elegoo.com/cc2c/elegoo_centauri_spec_comparison_tabs.xlsx"
_AN = "https://wiki.anycubic.com/"
_AN_SIZES = _AN + "en/software-and-app/new-page-anycubic-slicer-beta(orca-version)/print-size-range-restrictions"
_CORNER = "Bambu Studio keeps 18 x 28 mm free in the front left corner."

CATALOG: tuple[Printer, ...] = (
    Printer("bambu_a1_mini", "Bambu Lab", "A1 mini", 180, 180, 180, _BL + "a1-mini/tech-specs"),
    Printer("bambu_a1", "Bambu Lab", "A1", 256, 256, 256, _BL + "a1/tech-specs"),
    Printer("bambu_a2l", "Bambu Lab", "A2L", 330, 320, 325, _BL + "a2l/specs"),
    Printer("bambu_p1p", "Bambu Lab", "P1P", 256, 256, 256, "https://us.store.bambulab.com/products/p1s", note=_CORNER),
    Printer("bambu_p1s", "Bambu Lab", "P1S", 256, 256, 256, "https://us.store.bambulab.com/products/p1s", note=_CORNER),
    Printer("bambu_p2s", "Bambu Lab", "P2S", 256, 256, 256, _BL + "p2s/specs"),
    Printer("bambu_x1c", "Bambu Lab", "X1 Carbon", 256, 256, 256, "https://public-cdn.bambulab.com/store/bambulab-X1-carbon-tech-specs.pdf", note=_CORNER),
    Printer("bambu_x2d", "Bambu Lab", "X2D", 256, 256, 260, _BL + "x2d/specs", note="With the main nozzle. With both: 235.5 x 256 x 256 mm."),
    Printer("bambu_h2s", "Bambu Lab", "H2S", 340, 320, 340, "https://bambulab.com/en-us/h2s/tech-specs"),
    Printer("bambu_h2d", "Bambu Lab", "H2D", 325, 320, 325, "https://bambulab.com/en-us/h2d/tech-specs", note="With one nozzle. With both: 300 x 320 x 320 mm."),
    Printer("bambu_h2c", "Bambu Lab", "H2C", 325, 320, 320, _BL + "h2c/specs", note="With the left nozzle. With both: 300 x 320 x 320 mm."),
    Printer("prusa_mini", "Prusa", "MINI+", 180, 180, 180, _PR + "original-prusa-mini-semi-assembled-3d-printer-9/"),
    Printer("prusa_mk3s", "Prusa", "MK3S+", 250, 210, 210, _PR + "original-prusa-i3-mk3s-10th-anniversary-edition-3d-printer/"),
    Printer("prusa_mk4", "Prusa", "MK4", 250, 210, 220, _PR + "original-prusa-mini-semi-assembled-3d-printer-9/"),
    Printer("prusa_mk4s", "Prusa", "MK4S", 250, 210, 220, _PR + "original-prusa-mk4s-3d-printer/"),
    Printer("prusa_core_one", "Prusa", "CORE One / One+", 250, 220, 270, _PR + "prusa-core-one/"),
    Printer("prusa_core_one_l", "Prusa", "CORE One L / L+", 300, 300, 330, _PR + "prusa-core-one-l-2/"),
    Printer("prusa_xl", "Prusa", "XL / XL+", 360, 360, 360, _PR + "original-prusa-xl-semi-assembled-single-toolhead-3d-printer/"),
    Printer("prusa_ht90", "Prusa", "Pro HT90", 300, 300, 400, _PR + "prusa-pro-ht90/", is_round=True),
    Printer("creality_ender3", "Creality", "Ender-3 / Pro / V2", 220, 220, 250, _CR_ENDER),
    Printer("creality_ender3_neo", "Creality", "Ender-3 Neo / V2 Neo", 220, 220, 250, _CR_ENDER),
    Printer("creality_ender3_s1", "Creality", "Ender-3 S1 / S1 Pro", 220, 220, 270, _CR_ENDER),
    Printer("creality_ender3_v3_se", "Creality", "Ender-3 V3 SE", 220, 220, 250, _CR + "support/creality-ender-3-v3-se"),
    Printer("creality_ender3_v3_ke", "Creality", "Ender-3 V3 KE", 220, 220, 240, _CR + "support/creality-ender-3-v3-ke"),
    Printer("creality_ender3_v3", "Creality", "Ender-3 V3", 220, 220, 250, _CR + "support/creality-ender-3-v3"),
    Printer("creality_ender3_v3_plus", "Creality", "Ender-3 V3 Plus", 300, 300, 330, _CR + "support/creality-ender-3-v3-plus"),
    Printer("creality_ender3_v4", "Creality", "Ender-3 V4", 220, 220, 235, _CR_ENDER),
    Printer("creality_ender5_max", "Creality", "Ender-5 Max", 400, 400, 400, _CR_ENDER),
    Printer("creality_hi", "Creality", "Hi", 260, 260, 300, _CR + "products/creality-hi-combo"),
    Printer("creality_k1", "Creality", "K1", 220, 220, 250, _CR + "support/creality-k1-3d-printer"),
    Printer("creality_k1c", "Creality", "K1C", 220, 220, 250, _CR + "support/k1c-carbon-3d-printer"),
    Printer("creality_k1_se", "Creality", "K1 SE", 220, 220, 250, _CR + "support/creality-k1-se-3d-printer"),
    Printer("creality_k1_max", "Creality", "K1 Max", 300, 300, 300, _CR + "support/creality-k1-max-3d-printer"),
    Printer("creality_k2_se", "Creality", "K2 SE", 220, 215, 245, _CR + "products/k2-se"),
    Printer("creality_k2", "Creality", "K2", 260, 260, 260, _CR_K2),
    Printer("creality_k2_pro", "Creality", "K2 Pro", 300, 300, 300, _CR_K2),
    Printer("creality_k2_plus", "Creality", "K2 Plus", 350, 350, 350, _CR + "products/creality-k2-plus-cfs-combo"),
    Printer("elegoo_centauri_carbon", "Elegoo", "Centauri Carbon", 256, 256, 256, _EL_CENTAURI),
    Printer("elegoo_centauri_2", "Elegoo", "Centauri 2", 256, 256, 256, _EL_CENTAURI),
    Printer("elegoo_centauri_carbon_2", "Elegoo", "Centauri Carbon 2", 256, 256, 256, _EL_CENTAURI),
    Printer("elegoo_neptune4", "Elegoo", "Neptune 4", 225, 225, 265, _EL_PDF + "Neptune%204/3.%20User's%20Guide/1.User%20Manual/NEPTUNE%204%20%20User%20Manual-English-V1.7.pdf"),
    Printer("elegoo_neptune4_pro", "Elegoo", "Neptune 4 Pro", 225, 225, 265, _EL_PDF + "Neptune%204%20Pro/3.%20User's%20Guide/1.User%20Manual/NEPTUNE%204%20PRO-Manuel%20d%E2%80%99utilisation-V1.5.pdf"),
    Printer("elegoo_neptune4_plus", "Elegoo", "Neptune 4 Plus", 320, 320, 385, _EL_PDF + "Neptune%204%20Plus/3.%20User's%20Guide/1.User%20Manual/NEPTUNE%204%20PLUS-Manuel%20d%E2%80%99utilisation-V1.6.pdf"),
    Printer("elegoo_neptune4_max", "Elegoo", "Neptune 4 Max", 420, 420, 480, _EL_PDF + "Neptune%204%20Max/3.%20User's%20Guide/1.User%20Manual/NEPTUNE%204%20MAX%20User%20Manual-English-V1.8.pdf"),
    Printer("anycubic_kobra2", "Anycubic", "Kobra 2", 220, 220, 250, _AN + "en/fdm-3d-printer/kobra-2"),
    Printer("anycubic_kobra2_neo", "Anycubic", "Kobra 2 Neo", 220, 220, 250, _AN + "kobra-2/user/Anycubic%20Kobra%202%20Neo_User%20Manual_V1.3-EN.pdf"),
    Printer("anycubic_kobra2_pro", "Anycubic", "Kobra 2 Pro", 220, 220, 250, _AN + "kobra-2/user/Anycubic%20Kobra%202%20Pro%20User%20Manual-EN-V1.3.pdf"),
    Printer("anycubic_kobra2_plus", "Anycubic", "Kobra 2 Plus", 320, 320, 400, _AN + "kobra-2/user/Anycubic%20Kobra%202%20Plus_User%20Manual_V1.4-EN.pdf"),
    Printer("anycubic_kobra3", "Anycubic", "Kobra 3 / 3 V2", 250, 250, 260, _AN_SIZES),
    Printer("anycubic_kobra3_max", "Anycubic", "Kobra 3 Max", 420, 420, 500, _AN_SIZES),
    Printer("anycubic_kobra_s1", "Anycubic", "Kobra S1", 250, 250, 250, _AN_SIZES),
    Printer("anycubic_kobra_s1_max", "Anycubic", "Kobra S1 Max", 350, 350, 350, _AN + "en/fdm-3d-printer/kobra-s1-max/faq"),
)

MAKERS = tuple(dict.fromkeys(p.maker for p in CATALOG))
_BY_KEY = {p.key: p for p in CATALOG}


def by_key(key: str) -> Printer | None:
    return _BY_KEY.get(key)
