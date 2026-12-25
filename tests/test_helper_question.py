"""The question to the local model (docs/AI_HELPER_PLAN.md, step 2), with a stand-in for the model. ``helper_sentences`` holds the sentences the
real models were tried with; here every one of them goes through the checks with a perfectly filled-in form, and with bad ones."""

from __future__ import annotations

import json

import pytest

from assistant import question
from assistant.order import ACTIONS, SIDES, Place
from assistant.question import MAX_SENTENCE, SCHEMA, SYSTEM, ask
from sketch_ingest.local_ai.runtime import LocalAiPrivacyError, LocalVlmClient
from tests.helper_sentences import A, B, Want

HOLES = [w for w in A + B if w.action == "hole"]


class Model:
    """Answers with ``form`` and remembers what it was sent."""

    def __init__(self, **form: str) -> None:
        self.form, self.sent = form, []

    def chat_json(self, system_prompt, user_prompt, *, json_schema, max_tokens=0):
        self.sent.append((system_prompt, user_prompt, json_schema))
        return {"action": "hole", "size": "not said", "depth": "not said", "edge_distance": "not said", "place": "not_said", "side": "not_said"} | self.form


def test_only_the_sentence_is_sent():
    model = Model(size="5 mm", place="each_corner")
    order = ask(model, "  add a 5 mm hole\n in each corner ")
    assert order.size == 5 and order.sentence == "add a 5 mm hole in each corner"
    assert model.sent == [(SYSTEM, "Sentence: add a 5 mm hole in each corner", SCHEMA)]


@pytest.mark.parametrize("text", ["", "  \n", "a" * (MAX_SENTENCE + 1)])
def test_nothing_and_too_much_are_not_sent(text):
    model = Model()
    with pytest.raises(ValueError):
        ask(model, text)
    assert model.sent == []


def test_it_only_asks_this_computer():
    for url in ["http://192.168.0.5:8080", "https://example.com"]:
        with pytest.raises(LocalAiPrivacyError):
            LocalVlmClient(url)


def test_the_form_and_the_examples_agree():
    fields = SCHEMA["properties"]
    assert list(fields["action"]["enum"]) == list(ACTIONS)
    assert set(fields["place"]["enum"]) == {*Place, "not_said"} and set(fields["side"]["enum"]) == {*SIDES, "not_said"}
    for sentence, form in question._EXAMPLES:
        filled = json.loads(form)
        assert set(filled) == set(SCHEMA["required"])
        for key in ("size", "depth", "edge_distance"):  # the examples do what the rules say: copied, never made up
            assert filled[key] in ("not said", "through") or filled[key] in sentence, sentence
        for key in ("action", "place", "side"):
            assert filled[key] in fields[key]["enum"]


def test_the_examples_are_none_of_the_sentences_it_is_tried_with():
    tried = [w.text.lower() for w in A + B]
    assert len(tried) == len(set(tried)) == 150
    assert not {s.lower() for s, _form in question._EXAMPLES} & set(tried)


@pytest.mark.parametrize("want", HOLES, ids=lambda w: w.text[:50])
@pytest.mark.parametrize("wrong", [{}, {"size": "7 mm"}, {"depth": "through"}, {"place": "each_corner"}, {"place": "middle", "side": "top"}, {"place": "here"}, {"edge_distance": "5 mm"}])
def test_a_bad_answer_never_becomes_another_hole(want: Want, wrong):
    """Whatever the model gets wrong, what the order holds was typed, or the card asks."""
    order = ask(Model(**wrong), want.text, want.unit)
    if order.refused or want.asks:
        assert not order.ready
        return
    if order.ready:
        assert (order.size, order.depth, order.edge) == tuple(pytest.approx(v) if isinstance(v, float) else v for v in (want.size, want.depth, want.edge))
        assert (order.place, order.side) == (want.place, want.side)
