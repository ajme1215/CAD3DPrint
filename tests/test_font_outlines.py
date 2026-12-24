"""The letters that travel with the program, compared with the kernel's own font reader, which is not used by the program."""

import pytest
from OCP.NCollection import NCollection_Utf8String
from OCP.StdPrs import StdPrs_BRepFont

from cad_core import SketchPlane
from cad_core.modeling.font_outlines import FONT_FILE, clean_text, missing_characters, program_font
from cad_core.modeling.text_ops import _area, _face, text_letters

EVERYDAY = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,:;!?+-=/\\()[]{}<>#%&@*\"'_|~^$€£°±µ×÷ØøßÄÖÜäöüéèçñå½"


def test_every_everyday_letter_has_the_area_the_kernel_reads_from_the_same_file():
    kernel = StdPrs_BRepFont()
    assert kernel.Init(NCollection_Utf8String(str(FONT_FILE)), 100.0, 0)
    plane, sizes = SketchPlane.XY(), {}
    assert missing_characters(EVERYDAY) == ""
    for char in EVERYDAY:
        (letter,) = text_letters(char, 10.0)
        mine = sum(_area(_face(shape, lambda p: plane.to_3d(*p))) for shape in letter.shapes)
        sizes[char] = mine / _area(kernel.RenderGlyph(char))
    assert max(sizes.values()) / min(sizes.values()) == pytest.approx(1.0, abs=2e-3), sizes


def test_the_height_is_that_of_a_capital_letter_and_the_middle_is_at_zero():
    points = [p for letter in text_letters("HxH", 12.0) for shape in letter.shapes for o in shape for seg in o for p in seg]
    xs, ys = zip(*points)
    assert (min(ys), max(ys)) == pytest.approx((-6.0, 6.0))
    assert min(xs) + max(xs) == pytest.approx(0.0)


def test_holes_stay_with_their_letter():
    assert [len(shape) for letter in text_letters("B8io", 10.0) for shape in letter.shapes] == [3, 3, 1, 1, 2]


def test_text_is_cleaned_and_unknown_characters_are_named():
    assert clean_text("  a\n b\tu\u0308 ") == "a b ü"
    assert missing_characters("Box 漢字漢 1") == "漢字"
    assert missing_characters("שלום") == "שלום"  # the font has them, but they would run the wrong way
    assert program_font().glyph(" ").contours == ()


def test_the_licence_travels_with_the_font():
    assert "SIL OPEN FONT LICENSE" in (FONT_FILE.parent / "OFL.txt").read_text(encoding="utf-8")
