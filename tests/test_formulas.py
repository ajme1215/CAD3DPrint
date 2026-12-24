"""Formulas for lengths: what they mean, what is refused, and that nothing is ever run as code."""

from __future__ import annotations

import ast
import random
from pathlib import Path

import pytest

import cad_core.modeling.formulas as formulas
from cad_core.modeling.formulas import FormulaError, check_name, parse_formula, work_out

SIZES = {"wall": 3.0, "width": 80.0, "Höhe": 21.0, "a_1": 7.0}


def mm(text: str, unit: str = "mm") -> float:
    return parse_formula(text, unit, SIZES).value_mm(SIZES)


@pytest.mark.parametrize("text, value", [
    ("wall", 3), ("wall*2", 6), ("2 * wall", 6), ("width / 2 - 3 mm", 37), ("width/2-3", 37), ("wall + 1 in", 28.4), ("-wall + 10", 7),
    ("(width - 2*wall) / 2", 37), ("width - (wall + 1)", 76), ("width - wall - 1", 76), ("width / 4 / 2", 10), ("width / (4 / 2)", 40),
    ("wall * 1 1/2", 4.5), ("wall * (1/2)", 1.5), ("wall + 1/2", 3.5), ("wall + 1/2 in", 15.7), ("5", 5), ("2 * 3", 6), ("1,5 + wall", 4.5),
    ("wall × 2 − 1", 5), ("Höhe + a_1", 28), ("width / wall * wall", 80), ("wall * (width / wall)", 80), (".5 + wall", 3.5), ("2cm", 20),
    ('3/4" + wall', 22.05), ("+wall", 3), ("2*(1+2)*wall", 18), ("1½ in", 38.1), ("10 / 2 in", 127), ("wall - -2", 5),
])
def test_what_formulas_mean(text, value):
    assert mm(text) == pytest.approx(value)


def test_a_bare_number_is_in_the_unit_of_the_part_and_keeps_it():
    formula = parse_formula("wall + 2", "in")
    assert formula.text == "wall + 2 in" and formula.value_mm(SIZES) == pytest.approx(53.8)
    assert parse_formula(formula.text, "mm").value_mm(SIZES) == pytest.approx(53.8)
    assert parse_formula("wall * 2", "in").text == "wall * 2"
    assert parse_formula("wall + 3/4", "in").text == "wall + 3/4 in"
    assert parse_formula("wall + 2 * (1 + 2)", "in").value_mm({"wall": 0.0}) == pytest.approx(152.4)


@pytest.mark.parametrize("text, words", [
    ("", "type a size"), ("wall wall", "is missing before wall"), ("2 wall", "is missing before wall"), ("wall +", "ends too early"),
    ("(wall", "not closed"), ("wall)", "never opened"), ("* wall", "missing before *"), ("()", "missing before )"), ("(wall 2)", "missing before 2"),
    ("wall * wall", "area"), ("wall * 2 mm", "area"), ("2 / wall", "divided by a length"), ("width / wall", "not a length"),
    ("wall + width / wall", "cannot be added"), ("wall / 0", "divided by 0"), ("wall / (2 - 2)", "divided by 0"), ("1 1/0 in", "divided by 0"),
    ("wall / ((wall - wall) / width)", "divided by 0"), ("gap", "no size with the name gap"), ("Wall", "did you mean wall"), ("1-1/2 in + wall", "two things"),
    ("wall + 1,000", "without a comma"), ("2 ft", "use mm, cm or in"), ("wall + mm", "needs a number"), ("wall ** 2", "missing before *"),
    ("wall ^ 2", "not understood"), ("wall = 2", "not understood"), ("wall; 2", "not understood"), ("wall.real", "not understood"),
    ("2.5.1", "is missing"), ("(" * 60 + "wall" + ")" * 60, "too many"), ("-" * 90 + "wall", "too many"), ("1+" * 150 + "1", "too long"),
])
def test_what_is_refused_and_why(text, words):
    with pytest.raises(FormulaError, match=None) as err:
        mm(text)
    assert words in str(err.value), str(err.value)


@pytest.mark.parametrize("text", [
    "__import__('os').system('true')", "wall.__class__", "[1][0]", "wall if wall else 2", "lambda: 2", "exec('1')", "f'{wall}'", "wall\nimport os",
    "sqrt(4)", "max(wall, width)", "{}", "wall @ 2", "1e3", "0x10", "True", "'a'", "wall // 2", "wall % 2", "\x00", "wall\\2", "9" * 199 + "x",
])
def test_code_is_refused(text):
    with pytest.raises(FormulaError):
        mm(text)


def test_the_module_never_runs_text():
    tree = ast.parse(Path(formulas.__file__).read_text(encoding="utf-8"))
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert not called & {"eval", "exec", "compile", "__import__", "getattr", "globals"}


def test_too_large_is_refused_and_not_infinite():
    formula = parse_formula("wall * " + "9" * 180, "mm")
    with pytest.raises(FormulaError, match="too large"):
        formula.value_mm({"wall": 1e300})


@pytest.mark.parametrize("name", ["wall", "wall_2", "Wand", "Höhe", "D", "d_1"])
def test_good_names(name):
    assert check_name(f" {name} ") == name


@pytest.mark.parametrize("name, words", [
    ("", "type a name"), ("2wall", "start with a letter"), ("my wall", "cannot be a name"), ("a-b", "cannot be a name"), ("in", "unit"), ("MM", "unit"),
    ("inches", "unit"), ("ft", "unit"), ("d1", "dimensions of sketches"), ("D12", "dimensions of sketches"), ("WALL", "already"), ("x" * 41, "cannot"),
])
def test_bad_names(name, words):
    with pytest.raises(FormulaError) as err:
        check_name(name, ["wall"])
    assert words in str(err.value)


def of(**texts: str) -> dict:
    return {k: parse_formula(v, "mm") for k, v in texts.items()}


def test_names_can_use_names_in_any_order():
    assert work_out(of(gap="wall / 2", total="gap * 2 + width", wall="3", width="80")) == {"gap": 1.5, "total": 83, "wall": 3, "width": 80}
    chain = {f"n{i}": f"n{i + 1} + 1" for i in range(3000)} | {"n3000": "1"}
    assert work_out(of(**chain))["n0"] == 3001


def test_names_that_lead_back_to_themselves_are_refused_with_the_way():
    with pytest.raises(FormulaError, match="wall cannot use itself"):
        work_out(of(wall="wall + 1"))
    with pytest.raises(FormulaError) as err:
        work_out(of(x="wall", wall="gap * 2", gap="width - 1", width="wall"))
    assert "lead back to themselves" in str(err.value) and "x uses" not in str(err.value)
    for step in ("wall uses gap", "gap uses width", "width uses wall"):
        assert step in str(err.value)
    with pytest.raises(FormulaError, match="gap: there is no size with the name wall"):
        work_out(of(gap="wall"))


def test_renaming_changes_only_whole_names():
    formula = parse_formula("wall + wall_2 * 2", "mm").renamed("wall", "skin")
    assert formula.text == "skin + wall_2 * 2" and formula.names == {"skin", "wall_2"}


def test_written_formulas_mean_the_same_when_read_again():
    rng = random.Random(5)

    def any_of(depth: int) -> str:
        if depth == 0 or rng.random() < 0.25:
            return rng.choice(["wall", "width", "a_1", "2", "1 1/2", "3/4 in", "2.5 mm", "7", "3/8", '1/4"'])
        a, b = any_of(depth - 1), any_of(depth - 1)
        text = f"{a} {rng.choice('+-*/')} {b}"
        return rng.choice([text, f"({text})", f"-({text})", f"-{text}"])

    good = 0
    for _ in range(6000):
        text, unit = any_of(3), rng.choice(["mm", "in"])
        try:
            formula = parse_formula(text, unit)
            value = formula.value_mm(SIZES)
        except FormulaError:
            continue
        good += 1
        again = parse_formula(formula.text, "in" if unit == "mm" else "mm")
        assert again.text == formula.text and again.value_mm(SIZES) == pytest.approx(value, rel=1e-9), (text, formula.text)
    assert good > 1000


def test_any_text_gives_a_length_or_a_plain_refusal():
    rng = random.Random(6)
    pieces = ["wall", "2", " ", "+", "-", "*", "/", "(", ")", "in", "mm", '"', ".", ",", "1/2", "½", "''", "_", "é", "٣", "²", "\t", "ft"]
    for _ in range(20000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 9)))
        try:
            assert isinstance(parse_formula(text, "in", SIZES).value_mm(SIZES), float)
        except FormulaError as err:
            assert str(err)
