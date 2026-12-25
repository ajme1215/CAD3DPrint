"""Made-up sentences for the AI helper with what has to come out (docs/AI_HELPER_PLAN.md, step 2). Not the owner's: those are kept apart.

``A`` was used while the question to the model was written, ``B`` to find needless questions afterwards. ``C`` was written before those were
fixed and is asked once, at the end: only its result says something about new sentences. ``scripts/try_helper.py`` asks them.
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
    spacing: float | None = None
    edge_of: str = ""
    edge2: float | None = None
    edge2_of: str = ""
    along: str = ""
    rim: str = ""
    rim_width: float | None = None
    blind: bool = False
    which: str | None = None  # edges: "all", "side", "upright" or "here"
    sides: tuple[str, ...] = ()


C, M, H, ROW, EDGE = "each_corner", "middle", "here", "row", "from_one_edge"
BORE, SINK = "counterbore", "countersink"
W = Want


def no(text: str) -> Want:
    return Want(text, action="refused")


def E(text: str, action: str, size: float | None = None, which: str | None = None, sides: tuple[str, ...] = (), *, count: int | None = None, asks: bool = False, unit: str = "mm") -> Want:
    """Edges to round ("fillet") or to slant ("chamfer"); "" when the sentence does not say which of the two."""
    return Want(text, size, count=count, asks=asks, action=action or "edges", unit=unit, which=which, sides=sides)


ALL, SIDE_EDGES, UPRIGHT = "all", "side", "upright"
RND, CUT = "fillet", "chamfer"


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
    W("holes in each corner, 5 mm, not through, 8 mm deep", 5, 8, place=C, blind=True),
    W("a 5 mm hole in each corner except the front left", 5, place=C, asks=True),
    W("5 mm hole in each corner and round the top edges 2 mm", 5, place=C, asks=True),
    W("two 5 mm holes in the middle", 5, place=M, count=2),
    W("5 mm countersunk holes in each corner", 5, place=C, rim=SINK),
    W("a hole of about the size of a pencil in the middle", place=M, asks=True),
    W("make a hole twice as big as the other one in the middle", place=M, asks=True),
    W("make 4 1/4 inch holes in the corners", None, place=C, asks=True),
    W("a 5 mm hole in the top left corner", 5, asks=True),
    W("a hole in the middle, halfway through, 5 mm", 5, place=M, asks=True),
    W("5 mm hole only partway down in the middle", 5, place=M, asks=True),
    W("holes with 4 mm radius in the corners", None, place=C, asks=True),
    W("M3 threaded holes in the corners", 3.4, place=C, asks=True),
    W("a hole for a 1/4 inch bolt in the middle", 0.2656 * IN, place=M),
    W("5 cm hole in the middle", 50, place=M),
    W("screw holes in the corners", place=C),
    W("put a hole where i clicked, 7 mm", 7, place=H),
    W("hole for an M12 bolt in the middle", action="refused"),
    W("3 holes in a row, 20 mm apart", place=ROW, count=3, spacing=20),
    W("5 holes 4mm in a line along the front", 4, place=ROW, side="front", count=5, asks=True),
    W("a 5 mm hole 1 inch from the left edge", 5, None, IN, EDGE, edge_of="left"),
    W("hole 10 mm from the left and 20 mm from the front edge", None, None, 10, EDGE, edge_of="left", edge2=20, edge2_of="front"),
    E("round the edges", RND),
    E("round all edges 2mm", RND, 2, ALL),
    E("make the top edges softer, 1.5 mm", "", 1.5, SIDE_EDGES, ("top",)),
    E("chamfer top edges", CUT, None, SIDE_EDGES, ("top",)),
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
    W("counterbored M4 holes in the corners", 4.5, place=C, rim=BORE, rim_width=8),
    W("holes for heat set inserts M3 in each corner", 3.4, place=C, asks=True),
    W("5 mm hole through both walls in the middle", 5, place=M, asks=True),
    W("a hole in the corner, 6 mm", 6, asks=True),
    W("6 mm hole near the middle", 6, place=M, asks=True),
    W("a hole at an angle in the middle, 5 mm", 5, place=M, asks=True),
    W("holes for #8 screws in the corners", 0.18 * IN, place=C),
    W("a row of 5 mm holes along the top", 5, place=ROW, side="top", asks=True),
    W("make 6 holes in a line", place=ROW, count=6),
    W("two holes 30 mm apart, 4 mm wide", 4, place=ROW, count=2, spacing=30),
    W("5 mm hole 20 mm from the front edge", 5, None, 20, EDGE, edge_of="front"),
    W("a hole half an inch from the right edge and 1 inch from the top edge", None, None, IN / 2, EDGE, edge_of="right", edge2=IN, edge2_of="top"),
    E("round the corners", RND),
    no("round off the corners 5 mm"),
    E("smooth all the edges", "", None, ALL),
    E("bevel the bottom edge 1 mm", CUT, 1, SIDE_EDGES, ("bottom",)),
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

C_SET = [
    W("can u put 3mm holes in every corner 5mm from the edges", 3, None, 5, C),
    W("middle hole, 14 mm, all the way", 14, THRU, place=M),
    W("drill me a hole 6 mm wide right in the center", 6, place=M),
    W("we need four M4 holes, one at each corner", 4.5, place=C, count=4),
    W("holes at the 4 corners, 10 mm from each side, 5 mm across, thru", 5, THRU, 10, C, count=4),
    W("a tiny hole in the middle of the bottom, 1 mm", 1, place=M, side="bottom"),
    W("put a hole exactly in the middle with a diameter of 9 mm", 9, place=M),
    W("6mm hole here please and make it 4 mm deep", 6, 4, place=H),
    W("the hole goes here, 5 mm, through", 5, THRU, place=H),
    W("make holes in the corners for M5 screws", 5.5, place=C),
    W("center of the top, 1/2 inch hole, 1/4 inch deep", IN / 2, IN / 4, place=M, side="top"),
    W("0.5 hole in every corner, 1 from the edge, through all", 0.5 * IN, THRU, IN, C, unit="in"),
    W("hole of 8 in the middle", 8, place=M),
    W("holes 4.2 mm, corners, 9 mm to the edge", 4.2, None, 9, C),
    W("i want some holes in the corners of the plate, 6 mm wide", 6, place=C),
    W("corner holes, m3, through, 7 mm from the edges", 3.4, THRU, 7, C),
    W("a hole with 12 mm diameter in the middle of the left side", 12, place=M, side="left"),
    W("drill a hole 10 mm deep where i clicked, 3 mm wide", 3, 10, place=H),
    W("plese drill 5 mm holse in evry corner", 5, place=C),
    W("just one hole, middle, 7 mm, 7 mm deep", 7, 7, place=M, count=1),
    W("a hole for a pencil here, 8 mm", 8, place=H, asks=True),
    W("5 mm holes in three of the corners", 5, asks=True),
    W("a 6 mm hole a bit left of the middle", 6, place=M, asks=True),
    W("5 mm holes in the corners, same depth as the others", 5, place=C, asks=True),
    W("a 10 mm hole in the middle with a 2 mm rounding", 10, place=M, asks=True),
    W("tapered hole in the middle, 8 mm", 8, place=M, asks=True),
    W("6 mm hole in each corner but only on the right side", 6, place=C, asks=True),
    W("don't put a hole in the middle, 5 mm", 5, place=M, asks=True),
    W("6 to 8 mm hole in the middle", place=M, asks=True),
    W("a hole in the middle that nearly goes through, 5 mm", 5, place=M, asks=True),
    no("a grid of 5 mm holes"),
    W("4 mm hole 15 mm from the top edge", 4, None, 15, EDGE, edge_of="top"),
    W("holes every 10 mm along the edge", place=ROW, spacing=10, asks=True),
    no("make the hole in the middle smaller"),
    no("take out the corner holes"),
    E("fillet the corners with 3 mm", RND, 3),
    no("make the walls thinner"),
    no("scale it to 50 percent"),
    no("why is there a hole?"),
    no("add a 20 mm cylinder on top"),
]

#: Written after the review of 2026-12-24 and its fixes, with the same kinds of traps in other words. Asked once, before anything was changed for them.
D_SET = [
    W("hole 4 in wide in the center of the top, all the way", 4 * IN, THRU, place=M, side="top"),
    W("give me a hole 8 in the center, 3 deep", 8, 3, place=M),
    W("a hole of 7 in size in the middle", None, place=M, asks=True),
    W("6 mm holes in two of the corners, through", 6, THRU, asks=True),
    W("6 mm holes in a few corners, through", 6, THRU, asks=True),
    W("one 6 mm hole in a corner", 6, asks=True),
    W("6 mm hole in each of the corners, 9 mm from the edges", 6, None, 9, C),
    W("a 4 mm hole in the middle of the right face, 6 mm deep", 4, 6, place=M, side="right"),
    W("right side, in the middle, 4 mm hole", 4, place=M, side="right"),
    W("a 4 mm hole right here, right through", 4, THRU, place=H),
    W("the part is 60 mm wide, i need a 6 mm hole in the middle of it", 6, place=M, asks=True),
    W("put a hole in the middle of my 3 mm thick plate", None, place=M, asks=True),
    W("the 12 mm plate needs a hole here", None, place=H, asks=True),
    W("hole here, 4 mm, 9 mm", place=H, asks=True),
    W("corners: 4 mm holes, 9 mm in from the edges, 2 mm deep", 4, 2, 9, C),
    W("4 mm holes 9 mm from both edges in every corner", 4, None, 9, C),
    W("a 6 mm hole in the middle of the other hole", 6, place=M, asks=True),
    W("6 mm hole next to the big hole", 6, asks=True),
    W("hole for a 4 mm bolt here", 4.5, place=H),
    W("bolt hole here, 4 mm, through", None, THRU, place=H, asks=True),
    W("four M3 holes, one in every corner, 5 mm from the sides, through", 3.4, THRU, 5, C, count=4),
    W("2 holes in each corner, 3 mm", 3, place=C, count=2),
    W("a hole that is 6 mm across and 4 mm down in the middle", 6, 4, place=M),
    W("make a hole in the middle 5 mm wide and 2 mm deep", 5, 2, place=M),
    W("in the middle a 1/8 inch hole, through please", IN / 8, THRU, place=M),
    W("a 1.5 hole in the middle, half an inch deep", 1.5 * IN, IN / 2, place=M, unit="in"),
    W("5mm hole in teh midle of the botom", 5, place=M, side="bottom"),
    W("a 5 mm hole in the middle, but leave 1 mm at the bottom", 5, place=M, asks=True),
    W("a 5 mm hole in the middle, 2 mm from the bottom", 5, None, 2, EDGE, asks=True, edge_of="bottom", edge2_of="middle"),
    W("5 mm hole in the front left corner, 6 mm from the edges", 5, None, 6, asks=True),
    W("5 mm holes in the top corners, 6 mm from the edges", 5, None, 6, C, asks=True),
    W("one 5 mm hole in the middle and one in each corner", 5, asks=True),
    W("a 5 mm hole here and there", 5, asks=True),
    W("three 5 mm holes here", 5, place=H, count=3),
    W("5 mm hole 8 mm from the right edge", 5, None, 8, EDGE, edge_of="right"),
    W("six 4 mm holes in a line", 4, place=ROW, count=6),
    no("make the 5 mm hole 6 mm"),
    no("move the hole to the middle"),
    no("fill the hole in the middle"),
    no("round off the corners by 5 mm"),
]

#: Written with rows, named edges, US screws and screw heads (2026-12-25), before any model saw them. Asked once before anything was changed for them.
E_SET = [
    W("put 4 holes in a row, 6 mm each, 15 mm apart", 6, place=ROW, count=4, spacing=15),
    W("i need a line of 5 holes from left to right, 4 mm, all the way through", 4, THRU, place=ROW, count=5, along="left"),
    W("drill two 3 mm holes 25 mm apart on the front, 5 deep", 3, 5, place=ROW, side="front", count=2, spacing=25),
    W("three M4 screw holes in a row, spaced 1 inch, through", 4.5, THRU, place=ROW, count=3, spacing=IN),
    W("a row of holes across the middle, 5 mm", 5, place=ROW),
    W("make a row of six 1/8 inch holes, half an inch apart", IN / 8, place=ROW, count=6, spacing=IN / 2),
    W("3 holes in a line from front to back, 10 mm apart, 2 mm wide, 4 mm deep", 2, 4, place=ROW, count=3, spacing=10, along="front"),
    W("holes in a row 12 mm from the front edge, 5 mm wide, 20 mm apart", 5, None, 12, ROW, spacing=20, edge_of="front"),
    W("8 mm hole, 15 mm from the right edge and 15 mm from the back edge, through", 8, THRU, 15, EDGE, edge_of="right", edge2=15, edge2_of="back"),
    W("hole 3 mm wide, 5 from the left side and 7 from the front side", 3, None, 5, EDGE, edge_of="left", edge2=7, edge2_of="front"),
    W("a 6 mm hole in the middle but 10 mm from the back edge", 6, None, 10, EDGE, edge_of="back", edge2_of="middle", asks=True),
    W("5mm hole 1/2 inch in from the left edge", 5, None, IN / 2, EDGE, edge_of="left"),
    W("on the front, a 4 mm hole 6 mm from the top edge and 9 mm from the left edge", 4, None, 6, EDGE, side="front", edge_of="top", edge2=9, edge2_of="left"),
    W("a 10 mm hole 20 mm from one edge", 10, None, 20, EDGE),
    W("hole for a #6 screw in the middle, all the way", 0.1495 * IN, THRU, place=M),
    W("four holes for #10 bolts in the corners, 3/4 inch from the edges", 0.2055 * IN, None, 0.75 * IN, C, count=4),
    W("#12 screw hole here, through", 0.2344 * IN, THRU, place=H),
    W("holes for #4-40 screws in every corner", 0.1285 * IN, place=C),
    W("2 holes for 1/4 inch bolts, 40 mm apart", 0.2656 * IN, place=ROW, count=2, spacing=40),
    W("hole for a #14 screw in the middle", action="refused"),
    W("countersunk hole for a #8 screw in the middle, through", 0.18 * IN, THRU, place=M, rim=SINK, rim_width=0.359 * IN + 0.2),
    W("M5 holes in the corners with a counterbore", 5.5, place=C, rim=BORE, rim_width=9.5),
    W("drill an M3 hole here and countersink it", 3.4, place=H, rim=SINK, rim_width=6.92, asks=True),
    W("hole for an M6 screw in the middle with a recess for the head", 6.6, place=M, rim=BORE, rim_width=11),
    W("4 mm hole in the middle with an 8 mm countersink", 4, place=M, rim=SINK, rim_width=8),
    W("a hole for an M4 bolt in the middle, with a slanted rim", 4.5, place=M, rim=SINK),
    W("the bolt head should sit flush, M5 hole in the middle", 5.5, place=M, asks=True),
    W("5 mm hole in the middle with a 2 mm chamfer", 5, place=M, asks=True),
    W("a recess in the middle for a coin, 20 mm hole, 2 mm deep", 20, 2, place=M, asks=True),
    W("8 mm hole in the middle that does not go through", 8, place=M, blind=True),
    W("6 mm holes in the corners, don't go all the way through", 6, place=C, blind=True),
    W("3 holes, 5 mm", 5, count=3),
    W("holes x 6 in a row, 3 mm", 3, place=ROW, count=6),
    W("5 mm holes scattered everywhere", 5, asks=True),
    W("some holes wherever you like", asks=True),
    W("5 mm hole 10 mm above the bottom edge", 5, asks=True),
    W("5 holes in a circle, 4 mm", 4, count=5, asks=True),
    W("a 5 mm hole 10 mm from the hole on the left", 5, asks=True),
    no("two rows of four 3 mm holes"),
    E("round the rim of the hole", RND, asks=True),
    no("move the row 5 mm to the back"),
]

#: Written after the fixes of the review of 2026-12-25 and before any model saw them: a second hole, holes that are there, depths of a recess
F_SET = [
    W("6 mm hole here, through, and one more 15 mm from the right edge", asks=True, size=6, depth=THRU),
    W("drill 5 mm holes in all corners, 8 mm in, two of them countersunk", asks=True, size=5, place=C),
    W("a 4 mm hole in the middle and a second hole 4 mm in from the front", asks=True, size=4),
    W("put a 6 mm hole right under the top hole", 6, asks=True),
    W("3 mm hole beside the big one", 3, asks=True),
    W("make a 5 mm hole in the middle, 10 mm deep, countersunk for an M5 screw", asks=True, place=M, rim=SINK),
    W("M4 hole here with a counterbore 5 mm deep, all the way through", 4.5, THRU, place=H, rim=BORE, asks=True),
    W("hole for a 1/4-20 bolt in each corner, 1/2 inch from the edges", 0.2656 * IN, None, IN / 2, C),
    W("four evenly spaced 6 mm holes in a row, through", 6, THRU, place=ROW, count=4, spacing="evenly"),
    W("make the hole in the middle a bit wider", asks=True),
    W("M3 x 10 screw hole in the middle", 3.4, place=M, asks=True),
    W("one 8 mm hole in the middle, 5 mm deep, not through the bottom", 8, 5, place=M, blind=True, asks=True),
    W("5 mm hole in the middle of the back, 6 deep", 5, 6, place=M, side="back"),
    W("holes for #6 screws, one in each corner, 6 mm from the edges", 0.1495 * IN, None, 6, C),
    W("another 5 mm hole in the middle, through", 5, THRU, place=M),
    W("two 5 mm holes 20 mm apart, the left one 3 mm deep", 5, place=ROW, count=2, spacing=20, asks=True),
]

#: Edges. Written on 2026-12-25 before any model saw them
G_SET = [
    E("round over all the edges, 1.5 mm", RND, 1.5, ALL, asks=True),
    E("please fillet every edge 3mm", RND, 3, ALL),
    E("i want rounded edges all around the top, 2 mm", RND, 2, SIDE_EDGES, ("top",)),
    E("chamfer the lower edges by half a mm", CUT, 0.5, SIDE_EDGES, ("bottom",)),
    E("0.8 mm chamfer on the bottom edges", CUT, 0.8, SIDE_EDGES, ("bottom",)),
    E("put a 1/16 inch bevel on all edges", CUT, IN / 16, ALL),
    E("make the four upright edges round, radius 5", RND, 5, UPRIGHT, count=4),
    E("rouned edges 2mm on top please", RND, 2, SIDE_EDGES, ("top",)),
    E("fillet this edge with 4 mm", RND, 4, H),
    E("chamfer here 1mm", CUT, 1, H),
    E("round the edges of this face 1 mm", RND, 1, SIDE_EDGES),
    E("bevel the front and back edges 2 mm at 45 degrees", CUT, 2, SIDE_EDGES, ("front", "back")),
    E("round the top right edge 3 mm", RND, 3, SIDE_EDGES, ("top", "right")),
    E("round the corners", RND),
    E("can you make the corners round, 6 mm", RND, 6),
    no("the edges are too sharp"),
    E("smooth all the edges, 1 mm", "", 1, ALL),
    E("chamfer the edges", CUT),
    E("fillet", RND),
    E("add a 3 mm radius to the vertical edges", RND, 3, UPRIGHT),
    E("round all edges except the bottom ones 2 mm", RND, 2, asks=True),
    E("round the edges on the left a tiny bit", RND, None, SIDE_EDGES, ("left",), asks=True),
    E("round the edges as much as possible", RND, asks=True),
    E("round the edges 2 mm on top and 1 mm on the bottom", RND, None, asks=True),
    E("chamfer all edges M3", CUT, None, ALL, asks=True),
    E("round the inside edges of the pocket 1 mm", RND, 1, asks=True),
    E("round the rim of the big hole 1 mm", RND, 1, asks=True),
    E("bevel the upper edges .5", CUT, 0.5, SIDE_EDGES, ("top",)),
    E("round all 12 edges by 1 mm", RND, 1, ALL, count=12),
    E("give the outside edges a 1/8\" radius", RND, IN / 8, ALL, unit="in"),
    no("take the rounding off again"),
    no("make the fillet 3 mm instead of 2"),
    no("is a fillet stronger than a chamfer?"),
]
