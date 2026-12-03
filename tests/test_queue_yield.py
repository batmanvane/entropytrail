import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("queue_yield", Path(__file__).parents[1] / "scripts" / "queue_yield.py")
qy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qy)


def test_cpu_seconds():
    assert qy.cpu_seconds("0:05.09") == 5.09
    assert qy.cpu_seconds("1:40.33") == 100.33
    assert qy.cpu_seconds("2:01:00.50") == 7260.5
    assert qy.cpu_seconds("1-00:00:01.00") == 86401.0


def run(monkeypatch, tmp_path, frames, big=False, conn=1):
    """frames: list of (now, runner cpu seconds); returns the pause on/off sequence."""
    sent, calls = [], []
    monkeypatch.setattr(qy, "FLAG", tmp_path / "flag")
    monkeypatch.setattr(qy, "PAUSE_FILE", tmp_path / "pause")
    monkeypatch.setattr(qy, "log", lambda m: None)
    monkeypatch.setattr(qy, "ollama_big", lambda cmds, now: big)
    monkeypatch.setattr(qy, "queue_loaded", lambda: True)
    monkeypatch.setattr(qy, "ollama_connections", lambda: conn)
    real = qy.set_pause
    monkeypatch.setattr(qy, "set_pause", lambda on: (sent.append(on), real(on)))
    monkeypatch.setattr(qy.subprocess, "run", lambda args, **k: calls.append(args[-1]))
    dog = qy.Watchdog()
    for now, cpu in frames:
        monkeypatch.setattr(qy, "processes", lambda cpu=cpu: [
            (11, cpu, "/opt/homebrew/Cellar/ollama/x/libexec/ollama runner --model m"),
            (22, 5.0, "/Users/r/.venv/bin/python /Users/r/.venv/bin/et run-window --condition c")])
        dog.step(now)
    return sent, calls


def test_freeze_while_busy_and_continue_after_idle(monkeypatch, tmp_path):
    frames = [(0, 10.0), (1, 10.2), (2, 10.4), (30, 10.4), (62, 10.4)]
    sent, _ = run(monkeypatch, tmp_path, frames)
    assert sent == [True, False]


def test_idle_runner_never_freezes(monkeypatch, tmp_path):
    sent, _ = run(monkeypatch, tmp_path, [(0, 10.0), (1, 10.001), (2, 10.002)])
    assert sent == []


def test_large_model_stops_queue(monkeypatch, tmp_path):
    _, calls = run(monkeypatch, tmp_path, [(0, 10.0), (1, 10.0)], big=True)
    assert calls == ["stop"]


def test_wait_if_paused(monkeypatch, tmp_path):
    import threading
    from entropytrail import pause
    f = tmp_path / "p"
    monkeypatch.setattr(pause, "PAUSE_FILE", f)
    assert pause.wait_if_paused() == 0.0
    f.touch()
    threading.Timer(0.3, f.unlink).start()
    assert pause.wait_if_paused(poll_s=0.05) >= 0.25
    f.touch()
    assert pause.wait_if_paused(should_stop=lambda: True) < 0.1
    f.unlink()


def test_ollama_big_uses_tag_sizes(monkeypatch):
    monkeypatch.setattr(qy, "model_sizes", lambda now: {"vf-mistral-128b:latest": 93e9, "qwen3.6:35b-a3b": 24e9})
    assert qy.ollama_big(["/x/ollama runner --model vf-mistral-128b:latest --port 1"], 0)
    assert qy.ollama_big(["/x/ollama runner --model vf-mistral-128b --port 1"], 0)
    assert not qy.ollama_big(["/x/ollama runner --model qwen3.6:35b-a3b --port 2"], 0)


def test_runner_cpu_noise_without_request_is_ignored(monkeypatch, tmp_path):
    sent, _ = run(monkeypatch, tmp_path, [(0, 10.0), (1, 10.5), (2, 11.0)], conn=0)
    assert sent == []
