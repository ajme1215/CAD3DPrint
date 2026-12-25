"""The question to the local model: one sentence in, a filled-in order form out. ``assistant.order.check`` decides what of it counts.

The model sees the sentence and nothing of the part. It answers on this computer only (``LocalVlmClient`` refuses every other address).
"""

from __future__ import annotations

import json
from typing import Any, Protocol

from assistant.edges import EdgeOrder, read
from assistant.order import ACTIONS, NOT_SAID, SIDES, Order, Place

MAX_SENTENCE = 300
_MAX_TOKENS = 200
_TEXT = {"type": "string", "maxLength": 40}
SCHEMA: dict[str, object] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["action", "size", "depth", "edge_distance", "place", "side"],
    "properties": {
        "action": {"enum": list(ACTIONS)},
        "size": _TEXT,
        "depth": _TEXT,
        "edge_distance": _TEXT,
        "place": {"enum": [*Place, "not_said"]},
        "side": {"enum": [*SIDES, "not_said"]},
    },
}

_RULES = """You turn one sentence about a 3D part into an order form. The sentence may have typing mistakes.
Copy sizes letter by letter from the sentence. A size that is not in the sentence is "not said". Never calculate, never guess.
action: hole = a new hole is made (drill, bore, "holes for screws"). change_size = something that is already there gets another size. round_edges = edges are \
rounded or made softer. bevel_edges = edges are cut at a slant. hollow = the part is emptied. delete_step = something is removed. undo = the last change is taken \
back. something_else = every other wish, a question, or nonsense.
size = how wide the hole is, or its screw size. depth = how deep it goes, or "through" when it goes all the way. edge_distance = how far it is from the edges.
place: each_corner = in the corners. middle = in the middle or center. here = where the user clicked. row = several holes in a row or line, or with a distance \
between them. from_one_edge = measured from one or two named edges, such as the left edge.
side = the side of the part the hole is on, if the sentence names one."""


def _form(size: str = NOT_SAID, depth: str = NOT_SAID, edge: str = NOT_SAID, place: str = "not_said", side: str = "not_said", action: str = "hole") -> str:
    return json.dumps({"action": action, "size": size, "depth": depth, "edge_distance": edge, "place": place, "side": side})


_EXAMPLES = [
    ("drill 7 mm holes in the corners", _form("7 mm", place="each_corner")),
    ("make a hole in the corners", _form(place="each_corner")),
    ("one hole for an M5 bolt in the centre of the left side, all the way", _form("M5", "through", place="middle", side="left")),
    ("3/8 inch hole, 20 deep, 9 mm from the edges in every corner", _form("3/8 inch", "20", "9 mm", "each_corner")),
    ("holse 6mm wide on top at each cornr 11 from teh sides thru", _form("6mm", "through", "11", "each_corner", "top")),
    ("a 9 mm hole at this spot, half an inch deep", _form("9 mm", "half an inch", place="here")),
    ("five 3 mm holes in a line, 14 mm apart", _form("3 mm", place="row")),
    ("a 7 mm hole 2 inches from the back edge", _form("7 mm", edge="2 inches", place="from_one_edge")),
    ("hole in the bottom", _form(side="bottom")),
    ("smooth the upper edges", _form(action="round_edges")),
    ("cut the edges at an angle, 1 mm", _form("1 mm", action="bevel_edges")),
    ("empty it out, 3 mm thick", _form("3 mm", action="hollow")),
    ("the hole should be 9 mm", _form("9 mm", action="change_size")),
    ("get rid of the holes", _form(action="delete_step")),
    ("go back one step", _form(action="undo")),
    ("how long is it?", _form(action="something_else")),
]
SYSTEM = _RULES + "\n\nExamples:\n" + "\n".join(f"{a}\n{b}" for a, b in _EXAMPLES)


class Client(Protocol):
    def chat_json(self, system_prompt: str, user_prompt: str, *, json_schema: dict[str, object], max_tokens: int = ...) -> dict[str, Any]: ...


def tidy(sentence: str) -> str:
    """Without line breaks and double spaces. ``ValueError`` for nothing and for too much."""
    sentence = " ".join(sentence.split())
    if not sentence:
        raise ValueError("Type what should change.")
    if len(sentence) > MAX_SENTENCE:
        raise ValueError(f"That is too long. Use at most {MAX_SENTENCE} letters.")
    return sentence


def ask(client: Client, sentence: str, unit: str = "mm") -> Order | EdgeOrder:
    """The checked order for ``sentence``. Errors of the model server come through as they are."""
    sentence = tidy(sentence)
    return read(sentence, client.chat_json(SYSTEM, "Sentence: " + sentence, json_schema=SCHEMA, max_tokens=_MAX_TOKENS), unit)
