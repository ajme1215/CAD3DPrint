"""Ask the real local model the AI helper's test sentences and count: right, asked (a question or a "no" that was not needed), wrong.

    python scripts/try_helper.py A B C D E F G         every sentence of tests/helper_sentences.py in these sets
    python scripts/try_helper.py --file my_lines.txt   one sentence per line: shows what the card would say, nothing is counted
    --model qwen3-vl-4b-q4                             the smaller model (default: the 8B)

Runs on this computer only (``LlamaServerManager`` and ``LocalVlmClient`` refuse every other address).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assistant.edges import EdgeOrder
from assistant.order import Order
from assistant.question import ask
from sketch_ingest.local_ai import LlamaServerConfig, LlamaServerManager, LocalAiSettingsManager, LocalVlmClient, get_installed_paths
from tests import helper_sentences

FIELDS = ("size", "depth", "edge", "place", "side", "count", "spacing", "edge_of", "edge2", "edge2_of", "along", "rim", "rim_width", "blind")


def judge(want: helper_sentences.Want, order: Order | EdgeOrder) -> tuple[str, str]:
    """("right" / "asked" / "risky" / "wrong", why). Wrong: something else than what was typed stands in the order, or it would go on without
    asking. Risky: the same, but another question comes first, so that only a careful look at the card or the preview shows it."""
    if want.action == "refused":
        if order.refused:
            return "right", ""
        return ("asked", "not refused, but it asks about words") if order.unused else ("wrong", "taken for a hole")
    if order.refused:
        return "asked", f"said no: {order.refused}"
    if (want.action != "hole") is not isinstance(order, EdgeOrder):
        return "wrong", "edges taken for a hole, or a hole for edges"
    if isinstance(order, EdgeOrder):
        return _judge_edges(want, order)
    off = [f for f in FIELDS if not _same(getattr(order, f), getattr(want, f))]
    made_up = [f for f in off if getattr(order, f) not in (None, "")]
    stops = {q.key for q in order.questions()} & {"words", "number", "confirm", "screw", "recess"}
    if made_up:
        return "risky" if stops else "wrong", ", ".join(f"{f}: {getattr(order, f)}" for f in made_up)
    if want.asks and not stops and not off:
        return "wrong", "goes on without asking"
    if off or (stops and not want.asks):
        words = [order.sentence[a:b] for a, b in order.unused] + [n.text for n in order.spare]
        return "asked", ", ".join([*(f"{f}: {getattr(order, f)}" for f in off), *(f'about "{w}"' for w in words)])
    return "right", ""


def _judge_edges(want: helper_sentences.Want, order: EdgeOrder) -> tuple[str, str]:
    asked = {"edges": ""}.get(want.action, want.action)
    off = [f for f, a, b in (("kind", order.kind, asked), ("size", order.size, want.size), ("which", order.which, want.which), ("sides", order.sides, want.sides), ("count", order.count, want.count)) if not _same(a, b)]
    made_up = [f for f in off if getattr(order, f)]
    stops = {q.key for q in order.questions()} & {"words", "number"}
    if made_up:
        return "risky" if stops else "wrong", ", ".join(f"{f}: {getattr(order, f)}" for f in made_up)
    if want.asks and not stops:
        return "wrong", "goes on without asking"
    if off or (stops and not want.asks):
        return "asked", ", ".join([*(f"{f}: {getattr(order, f)}" for f in off), *(f'about "{order.sentence[a:b]}"' for a, b in order.unused), *(f'about "{n.text}"' for n in order.spare)])
    return "right", ""


def _same(a: object, b: object) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) < 1e-3
    return (a or None) == (b or None)


def on_the_card(order: Order | EdgeOrder) -> str:
    if order.refused:
        return "No: " + order.refused
    taken = [f'{order.sentence[m.start : m.end]} = {m.meaning}' for m in order.marks]
    return "; ".join(taken) + "".join(f"\n      asks: {q.text}" for q in order.questions())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sets", nargs="*")
    parser.add_argument("--file", type=Path)
    parser.add_argument("--unit", default="mm")
    parser.add_argument("--model", default="qwen3-vl-8b-q4")
    args = parser.parse_args()
    from PySide6.QtCore import QCoreApplication  # finds where the models are

    QCoreApplication.setOrganizationName("CAD3DPrint")
    QCoreApplication.setApplicationName("CAD3DPrint")
    settings = LocalAiSettingsManager()
    binary, model, mmproj = get_installed_paths(args.model, engine_id=settings.load().selected_engine_id or None, data_dir=settings.effective_data_dir())
    with LlamaServerManager(LlamaServerConfig(server_binary=binary, model_path=model, mmproj_path=mmproj)) as server:
        client = LocalVlmClient(server.base_url)
        if args.file:
            for i, line in enumerate(filter(str.strip, args.file.read_text(encoding="utf-8").splitlines()), 1):
                print(f"{i:3}. {line.strip()}\n      {on_the_card(ask(client, line, args.unit))}")
        for name in args.sets:
            wants, count, start = getattr(helper_sentences, f"{name}_SET" if len(name) == 1 and name > "B" else name), {"right": 0, "asked": 0, "risky": 0, "wrong": 0}, time.perf_counter()
            for want in wants:
                order = ask(client, want.text, want.unit)
                verdict, why = judge(want, order)
                count[verdict] += 1
                if verdict != "right":
                    print(f"  {verdict}: {want.text!r}: {why}")
            print(f"{args.model} set {name}: {count} of {len(wants)}, {(time.perf_counter() - start) / len(wants):.2f} s each", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
