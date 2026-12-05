"""Tests for strict unit tracking and mm/inch conversions."""

import math
import pytest

from cad_core.units import MM_PER_INCH, Angle, DocumentUnits, Length, Unit


def test_length_exact_conversions():
    one_inch = Length.from_inch(1.0)
    assert one_inch.mm == pytest.approx(25.4, abs=1e-12)
    assert one_inch.inch == pytest.approx(1.0, abs=1e-12)
    assert one_inch.to(Unit.MM) == pytest.approx(25.4)
    assert one_inch.to(Unit.INCH) == pytest.approx(1.0)

    ten_mm = Length.from_mm(10.0)
    assert ten_mm.inch == pytest.approx(10.0 / MM_PER_INCH, abs=1e-12)


def test_length_parse_and_format():
    assert Length.parse("2 in").mm == pytest.approx(50.8)
    assert Length.parse('0.5"').mm == pytest.approx(12.7)
    assert Length.parse("12.5 mm").mm == pytest.approx(12.5)
    assert Length.parse("40", default_unit=Unit.MM).mm == pytest.approx(40.0)
    assert Length.parse("1", default_unit=Unit.INCH).mm == pytest.approx(25.4)

    l = Length.from_mm(25.4)
    assert l.format(Unit.MM, 2) == "25.40 mm"
    assert l.format(Unit.INCH, 3) == "1.000 in"

    with pytest.raises(ValueError):
        Length.parse("abc mm")


def test_length_arithmetic_and_serialization():
    a = Length.from_mm(10.0)
    b = Length.from_inch(1.0)
    assert (a + b).mm == pytest.approx(35.4)
    assert (b - a).mm == pytest.approx(15.4)
    assert (2.0 * a).mm == pytest.approx(20.0)
    assert (b / a) == pytest.approx(2.54)
    assert a < b

    rt = Length.from_dict(b.to_dict())
    assert rt == b


def test_angle_and_document_units():
    ang = Angle.from_degrees(90.0)
    assert ang.radians == pytest.approx(math.pi / 2.0)
    assert Angle.from_radians(math.pi).degrees == pytest.approx(180.0)

    du = DocumentUnits(Unit.INCH)
    assert du.to_display(Length.from_mm(25.4)) == pytest.approx(1.0)
    assert du.from_display(2.0).mm == pytest.approx(50.8)
    assert du.area_scale() == pytest.approx(1.0 / (25.4 ** 2))
    assert du.volume_scale() == pytest.approx(1.0 / (25.4 ** 3))
    assert du.area_suffix() == "in^2"
    assert du.volume_suffix() == "in^3"
