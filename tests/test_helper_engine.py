"""Starting, waiting for and stopping the helper's model (docs/AI_HELPER_PLAN.md, step 4), with a small stand-in for llama-server."""

from __future__ import annotations

import textwrap
import threading
import time
from pathlib import Path

import pytest

import assistant.engine as engine_module
from assistant.engine import IDLE_S, HelperCancelled, HelperEngine, HelperNotReady, HelperSwitch
from assistant.order import Place
from sketch_ingest.local_ai import JsonFileSettingsStore, LlamaServerConfig, LlamaServerManager, LocalAiSettingsManager
from sketch_ingest.local_ai.runtime import _LIVE_MANAGERS

ANSWER = '{"action": "hole", "size": "5 mm", "depth": "not said", "edge_distance": "not said", "place": "each_corner", "side": "not_said"}'


def fake_server(path: Path, *, start_s: float = 0.0, answer_s: float = 0.0, answer: str = ANSWER) -> Path:
    import sys

    path.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import http.server, json, sys, time
        port = int(sys.argv[sys.argv.index("--port") + 1])
        time.sleep({start_s})
        class Handler(http.server.BaseHTTPRequestHandler):
            def reply(self, data):
                body = json.dumps(data).encode()
                self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            def do_GET(self): self.reply({{"status": "ok"}})
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                time.sleep({answer_s})
                self.reply({{"choices": [{{"message": {{"content": {answer!r}}}}}]}})
            def log_message(self, *a): pass
        http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
        """), encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.fixture
def make(tmp_path, monkeypatch):
    """An engine whose model is the stand-in; what it started is gone after the test."""
    made: list[HelperEngine] = []

    def build(clock=time.monotonic, **server) -> HelperEngine:
        files = (fake_server(tmp_path / f"server{len(made)}", **server), tmp_path / "model.gguf", tmp_path / "mmproj.gguf")
        for f in files[1:]:
            f.write_bytes(b"x")
        monkeypatch.setattr(engine_module, "get_installed_paths", lambda *_a, **_k: files)
        made.append(HelperEngine(JsonFileSettingsStore(tmp_path / "settings.json"), clock=clock))
        return made[-1]

    yield build
    for engine in made:
        engine.stop()
    assert not [m for m in list(_LIVE_MANAGERS) if m.is_running()]


def in_background(engine: HelperEngine, sentence="add a 5 mm hole in each corner"):
    out: list = []

    def run():
        try:
            out.append(engine.ask(sentence))
        except Exception as exc:
            out.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    return thread, out


def wait_until(check, limit=10.0):
    end = time.monotonic() + limit
    while not check():
        assert time.monotonic() < end, "too slow"
        time.sleep(0.01)


def test_it_starts_with_the_first_sentence_and_stays_for_the_next(make):
    engine = make()
    assert not engine.running and engine.downloaded
    order = engine.ask("add a 5 mm hole in each corner")
    assert (order.size, order.place) == (5, Place.EACH_CORNER) and engine.running
    server = engine._server
    engine.ask("add a 5 mm hole in each corner")
    assert engine._server is server
    engine.stop()
    assert not engine.running and not server.is_running()
    assert engine.ask("add a 5 mm hole in each corner").size == 5  # and it can start again


def test_it_stops_after_some_idle_minutes(make):
    now = [1000.0]
    engine = make(clock=lambda: now[0])
    assert not engine.stop_if_idle()
    engine.ask("add a 5 mm hole in each corner")
    now[0] += IDLE_S - 1
    assert not engine.stop_if_idle() and engine.running
    now[0] += 2
    assert engine.stop_if_idle() and not engine.running


@pytest.mark.parametrize("slow", [{"start_s": 30}, {"answer_s": 30}])
def test_cancel_while_it_starts_and_while_it_thinks(make, slow):
    engine = make(**slow)
    thread, out = in_background(engine)
    wait_until(lambda: engine._server is not None and engine._server._proc is not None)
    time.sleep(0.5)
    begun = time.monotonic()
    engine.stop()
    thread.join(5)
    assert not thread.is_alive() and time.monotonic() - begun < 4 and isinstance(out[0], HelperCancelled) and not engine.running


def test_cancel_at_any_moment_leaves_no_model_behind(make):
    engine = make()
    for k in range(12):
        thread, out = in_background(engine)
        time.sleep(0.004 * k * k)
        engine.stop()
        thread.join(10)
        assert not thread.is_alive() and (isinstance(out[0], HelperCancelled) or getattr(out[0], "size", None) == 5), out
        assert not [m for m in list(_LIVE_MANAGERS) if m.is_running()], k


def test_two_sentences_at_once_are_refused(make):
    engine = make(answer_s=1.0)
    thread, out = in_background(engine)
    wait_until(lambda: engine._asking)
    with pytest.raises(HelperNotReady, match="still thinking"):
        engine.ask("add a 5 mm hole in each corner")
    thread.join(10)
    assert out[0].size == 5


def test_it_gives_way_to_a_drawing_and_waits_while_one_is_read(make, tmp_path):
    engine = make(answer_s=20)
    thread, out = in_background(engine)
    wait_until(lambda: engine.running)
    time.sleep(0.5)
    config = LlamaServerConfig(fake_server(tmp_path / "drawing"), tmp_path / "model.gguf", tmp_path / "mmproj.gguf")
    with LlamaServerManager(config) as drawing:
        thread.join(5)
        assert not thread.is_alive() and isinstance(out[0], HelperCancelled) and "drawing" in str(out[0]) and not engine.running and drawing.is_running()
        with pytest.raises(HelperNotReady, match="drawing is being read"):
            engine.ask("add a 5 mm hole in each corner")
        assert drawing.is_running()
    engine = make()
    assert engine.ask("add a 5 mm hole in each corner").size == 5


def test_a_model_that_dies_or_talks_nonsense(make, tmp_path):
    engine = make(answer="no form")
    with pytest.raises(HelperNotReady, match="did not answer"):
        engine.ask("add a 5 mm hole in each corner")
    assert engine.running  # one bad answer is no reason to load it again
    engine._server._proc.kill()
    engine._server._proc.wait()
    engine = make()
    engine.ask("add a 5 mm hole in each corner")
    engine._server._proc.kill()
    engine._server._proc.wait()
    assert engine.ask("add a 5 mm hole in each corner").size == 5  # it is started again


def test_without_the_model_it_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_module, "get_installed_paths", lambda *_a, **_k: None)
    engine = HelperEngine(JsonFileSettingsStore(tmp_path / "s.json"))
    assert not engine.downloaded
    with pytest.raises(HelperNotReady, match="not on this computer"):
        engine.ask("add a 5 mm hole in each corner")
    LocalAiSettingsManager(JsonFileSettingsStore(tmp_path / "s.json")).set_selected_tier("a model of last year", "x")
    monkeypatch.undo()
    assert not HelperEngine(JsonFileSettingsStore(tmp_path / "s.json")).downloaded


def test_an_empty_sentence_never_starts_the_model(make):
    engine = make()
    with pytest.raises(ValueError):
        engine.ask("  ")
    assert engine._server is None


def test_two_switches(tmp_path):
    """Who agreed to the AI for drawings has not agreed to this one, and the other way round."""
    store = JsonFileSettingsStore(tmp_path / "s.json")
    drawings, helper = LocalAiSettingsManager(store), HelperSwitch(store)
    assert not helper.on and not helper.warned
    drawings.enable_local_ai(warning_acknowledged=True)
    assert not helper.on and not helper.warned
    helper.turn_on()
    drawings.disable_local_ai()
    assert HelperSwitch(JsonFileSettingsStore(tmp_path / "s.json")).on and not drawings.load().use_local_ai
    helper.turn_off()
    assert not helper.on and helper.warned
