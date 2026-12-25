"""Made-up sentences for the AI helper with what has to come out (docs/AI_HELPER_PLAN.md, step 2). Not the owner's: those are kept apart.

``A`` was used while the question to the model was written. ``B`` was not: only its result says something about new sentences.
"""

from __future__ import annotations

from typing import NamedTuple

IN = 25.4
THRU = "through"


class Want(NamedTuple):
    text: str
    size: float | None = None
    depth: float | str | None = None
    edge: float | None = None
    place: str | None = None
    side: str = ""
    count: int | None = None
    asks: bool = False  # something is left over or can be read in two ways: the card has to ask
    action: str = "hole"  # "refused": said to be impossible, whatever the reason
    unit: str = "mm"


C, M, H = "each_corner", "middle", "here"
W = Want


def no(text: str) -> Want:
    return Want(text, action="refused")


A = [
    W("add a 5 mm hole in each corner", 5, place=C),
    W("add a hole in each corner", place=C),
    W("put 4 holes for M3 screws in the corners, 6mm from the edges", 3.4, None, 6, C, count=4),
    W('drill a 1/4" hole through the middle', IN / 4, THRU, place=M),
    W("hole in the middle of the front, 8 wide and 12 deep", 8, 12, place=M, side="front"),
    W("make a 5 mm hole here", 5, place=H),
    W("i need holes in all corners 4.5mm thru, 10 mm in from the sides", 4.5, THRU, 10, C),
    W("hole"),
    W("ad 5mm hoels in teh cornres", 5, place=C),
    W("5mm holes corners", 5, place=C),
    W("hole middle 6mm", 6, place=M),
    W("can you please put a 6 mm hole in the center", 6, place=M),
    W("I want a hole in the middle that goes all the way through", None, THRU, place=M),
    W("drill thru the center 10mm", 10, THRU, place=M),
    W("m4 screw holes in every corner, 7 mm from the edge", 4.5, None, 7, C),
    W("a hole for an m3 screw here", 3.4, place=H),
    W("hole for a 4 mm screw in the middle", 4.5, place=M),
    W("holes for m5 bolts in all four corners", 5.5, place=C, count=4),
    W("half inch hole in the middle, all the way through", IN / 2, THRU, place=M),
    W("3/8 in hole in the center 1/2 in deep", IN * 3 / 8, IN / 2, place=M),
    W("holes in the corners 1/4 wide, 1/2 in from the edges", IN / 4, None, IN / 2, C, unit="in"),
    W("a 0.2 hole in each corner, 0.5 from the edges, through", 0.2 * IN, THRU, 0.5 * IN, C, unit="in"),
    W("5 mm hole in the middle of the top", 5, place=M, side="top"),
    W("put a 12 mm hole in the left side", 12, side="left"),
    W("hole on the right side, in the middle, 4 mm wide and 6 mm deep", 4, 6, place=M, side="right"),
    W("drill the bottom in every corner, 3 mm, 5 mm deep", 3, 5, place=C, side="bottom"),
    W("20 mm deep hole in the middle", None, 20, place=M),
    W("make a hole 8 mm deep and 3 mm wide here", 3, 8, place=H),
    W("corner holes 3mm", 3, place=C),
    W("four 5 mm holes in the corners, 8 mm from the edges, all the way through", 5, THRU, 8, C, count=4),
    W("a hole that goes 5 mm down in the middle", None, 5, place=M),
    W("holes in each corner, 5 mm, not through, 8 mm deep", 5, 8, place=C),
    W("a 5 mm hole in each corner except the front left", 5, place=C, asks=True),
    W("5 mm hole in each corner and round the top edges 2 mm", 5, place=C, asks=True),
    W("two 5 mm holes in the middle", 5, place=M, count=2),
    W("5 mm countersunk holes in each corner", 5, place=C, asks=True),
    W("a hole of about the size of a pencil in the middle", place=M, asks=True),
    W("make a hole twice as big as the other one in the middle", place=M, asks=True),
    W("make 4 1/4 inch holes in the corners", None, place=C, asks=True),
    W("a 5 mm hole in the top left corner", 5, asks=True),
    W("a hole in the middle, halfway through, 5 mm", 5, place=M, asks=True),
    W("5 mm hole only partway down in the middle", 5, place=M, asks=True),
    W("holes with 4 mm radius in the corners", None, place=C, asks=True),
    W("M3 threaded holes in the corners", 3.4, place=C, asks=True),
    W("a hole for a 1/4 inch bolt in the middle", None, place=M, asks=True),
    W("5 cm hole in the middle", 50, place=M),
    W("screw holes in the corners", place=C),
    W("put a hole where i clicked, 7 mm", 7, place=H),
    W("hole for an M12 bolt in the middle", action="refused"),
    no("3 holes in a row, 20 mm apart"),
    no("5 holes 4mm in a line along the front"),
    no("a 5 mm hole 1 inch from the left edge"),
    no("hole 10 mm from the left and 20 mm from the front edge"),
    no("round the edges"),
    no("round all edges 2mm"),
    no("make the top edges softer, 1.5 mm"),
    no("chamfer top edges"),
    no("make it hollow with 2 mm walls, open at the top"),
    no("make the plate 15 mm thick"),
    no("make the hole bigger"),
    no("change the hole to 6 mm"),
    no("the holes are too small, 6 mm please"),
    no("remove the hole"),
    no("delete the holes in the corners"),
    no("take that back"),
    no("undo"),
    no("make me a gear with 20 teeth"),
    no("write HELLO on the top"),
    no("what is the weight of this?"),
    no("asdf"),
    no("make it nicer"),
    no("move the hole 5 mm to the left"),
    no("turn it upside down"),
    no("fill the hole in the middle"),
    no("how wide is the hole?"),
]

B = [
    W("please add 6 mm holes to all the corners", 6, place=C),
    W("drill a hole in every corner", place=C),
    W("corners need holes for M4 screws, 8 mm from the edges", 4.5, None, 8, C),
    W("hole dead center 9mm thru", 9, THRU, place=M),
    W("center hole 1 inch", IN, place=M),
    W("a hole here, 3 mm, 10 deep", 3, 10, place=H),
    W("4mm hloes in al corners 6 mm frm edges", 4, None, 6, C),
    W("give me an M3 hole at each corner 5mm in from the edges and all the way through", 3.4, THRU, 5, C),
    W("i want a big hole in the middle", place=M),
    W("put one hole in the middle, 20 mm across", 20, place=M, count=1),
    W("bore 8mm in the middle 15 deep", 8, 15, place=M),
    W("hole through the middle", None, THRU, place=M),
    W("need holes at the corners, diameter 5, distance from edges 10", 5, None, 10, C),
    W("2 mm hole in the middle of the back", 2, place=M, side="back"),
    W("a 6 mm hole in the middle of the right side, 10 mm deep", 6, 10, place=M, side="right"),
    W("on the bottom, in the center, a 5 mm hole 3 mm deep", 5, 3, place=M, side="bottom"),
    W("top face, every corner, 4 mm holes", 4, place=C, side="top"),
    W("put a hole in the front", side="front"),
    W("1/2 inch hole in the center", IN / 2, place=M),
    W('3/16" holes in each corner, 3/8" from the edges', IN * 3 / 16, None, IN * 3 / 8, C),
    W("1 1/2 in hole in the middle right through", 1.5 * IN, THRU, place=M),
    W("an inch wide hole in the middle", IN, place=M),
    W("quarter inch holes in the corners, half an inch from the edges, through", IN / 4, THRU, IN / 2, C),
    W("a .25 hole in the middle", 0.25 * IN, place=M, unit="in"),
    W("hole in the center 3/4 wide 1/4 deep", IN * 0.75, IN / 4, place=M, unit="in"),
    W("all 4 corners, 5mm holes, 7mm from the edge", 5, None, 7, C, count=4),
    W("drill four holes for m6 bolts in the corners", 6.6, place=C, count=4),
    W("hole for a 3 mm screw here, all the way", 3.4, THRU, place=H),
    W("screw hole M2.5 in the middle", 2.9, place=M),
    W("m8 bolt hole middle through", 9, THRU, place=M),
    W("holes in teh corners 5,5 mm wide 12 mm form the edges", 5.5, None, 12, C),
    W("makea hole in the midle 5mm", 5, place=M),
    W("hoel 7mm hrere", 7, place=H),
    W("I would like to have holes of 4 mm in each of the corners", 4, place=C),
    W("the corners should get 3 mm holes, 4 mm deep, 6 mm from the edges", 3, 4, 6, C),
    W("a small hole at this point, 2 mm", 2, place=H),
    W("deep hole in the middle, 30 mm", None, place=M, asks=True),
    W("holes in the corners but not the back ones, 5 mm", 5, place=C, asks=True),
    W("only one 5 mm hole in the middle", 5, place=M, count=1),
    W("a 5 mm hole in the middle and four 3 mm holes in the corners", asks=True),
    W("5 mm hole in the middle then hollow it out", 5, place=M, asks=True),
    W("square hole in the middle 10 mm", 10, place=M, asks=True),
    W("a 5 by 20 mm slot hole in the middle", None, place=M, asks=True),
    W("counterbored M4 holes in the corners", 4.5, place=C, asks=True),
    W("holes for heat set inserts M3 in each corner", 3.4, place=C, asks=True),
    W("5 mm hole through both walls in the middle", 5, place=M, asks=True),
    W("a hole in the corner, 6 mm", 6, asks=True),
    W("6 mm hole near the middle", 6, place=M, asks=True),
    W("a hole at an angle in the middle, 5 mm", 5, place=M, asks=True),
    W("holes for #8 screws in the corners", None, place=C, asks=True),
    no("a row of 5 mm holes along the top"),
    no("make 6 holes in a line"),
    no("two holes 30 mm apart, 4 mm wide"),
    no("5 mm hole 20 mm from the front edge"),
    no("a hole half an inch from the right edge and 1 inch from the top edge"),
    no("round the corners"),
    no("round off the corners 5 mm"),
    no("smooth all the edges"),
    no("bevel the bottom edge 1 mm"),
    no("take the sharp edges off"),
    no("hollow it out"),
    no("make it a box with 2 mm walls"),
    no("make the plate twice as long"),
    no("the hole should be 2 mm wider"),
    no("make the holes 1/4 inch instead"),
    no("get rid of that hole"),
    no("go back"),
    no("add a pin on top, 10 mm high"),
    no("make a copy next to it"),
    no("save the part"),
    no("is this printable?"),
    no("put my name on the front"),
    no("make a thread M8 on the pin"),
    no("hello"),
    no("close the hole"),
]
