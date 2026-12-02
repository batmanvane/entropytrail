import importlib.util
import signal
from pathlib import Path

spec = importlib.util.spec_from_file_location("queue_yield", Path(__file__).parents[1] / "scripts" / "queue_yield.py")
qy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qy)


def test_cpu_seconds():
    assert qy.cpu_seconds("0:05.09") == 5.09
    assert qy.cpu_seconds("1:40.33") == 100.33
    assert qy.cpu_seconds("2:01:00.50") == 7260.5
    assert qy.cpu_seconds("1-00:00:01.00") == 86401.0


def run(monkeypatch, tmp_path, frames, big=False):
    """frames: list of (now, runner cpu seconds); returns the signals sent to the et job."""
    sent, calls = [], []
    monkeypatch.setattr(qy, "FLAG", tmp_path / "flag")
    monkeypatch.setattr(qy, "log", lambda m: None)
    monkeypatch.setattr(qy, "ollama_big", lambda: big)
    monkeypatch.setattr(qy, "queue_loaded", lambda: True)
    monkeypatch.setattr(qy, "signal_all", lambda pids, sig: sent.append((tuple(pids), sig)))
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
    assert sent == [((22,), signal.SIGSTOP), ((22,), signal.SIGCONT)]


def test_idle_runner_never_freezes(monkeypatch, tmp_path):
    sent, _ = run(monkeypatch, tmp_path, [(0, 10.0), (1, 10.001), (2, 10.002)])
    assert sent == []


def test_large_model_stops_queue(monkeypatch, tmp_path):
    _, calls = run(monkeypatch, tmp_path, [(0, 10.0), (1, 10.0)], big=True)
    assert calls == ["stop"]
