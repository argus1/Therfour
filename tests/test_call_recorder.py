"""Opt-in demo-backup call recorder: timeline, quota and file handling."""

from __future__ import annotations

import json
import stat
import wave

from app.core.config import settings
from app.services import call_recorder
from app.services.call_recorder import SAMPLE_RATE, CallRecorder

SILENCE = b"\xff"  # mu-law zero
LOUD = b"\x00"  # mu-law full-scale negative


def _recorder(tmp_path, seconds=60) -> CallRecorder:
    return CallRecorder(tmp_path, seconds)


def test_disabled_by_default():
    assert settings.call_recording_dir == ""
    assert call_recorder.maybe_start() is None


def test_quota_stops_recording_after_max_files(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "call_recording_dir", str(tmp_path))
    monkeypatch.setattr(settings, "call_recording_max_calls", 1)
    assert call_recorder.maybe_start() is not None
    (tmp_path / "call-20261210T000000Z.wav").write_bytes(b"x")
    assert call_recorder.maybe_start() is None


def test_outbound_queues_behind_playing_audio_and_clear_truncates(tmp_path):
    rec = _recorder(tmp_path)
    rec.add_inbound(SILENCE * SAMPLE_RATE)  # clock = 1 s
    rec.add_outbound(LOUD * SAMPLE_RATE)  # plays 1-2 s
    rec.add_outbound(LOUD * SAMPLE_RATE)  # queued, plays 2-3 s
    assert [s for s, _ in rec._outbound] == [SAMPLE_RATE, 2 * SAMPLE_RATE]
    rec.add_inbound(SILENCE * (SAMPLE_RATE // 2))  # clock = 1.5 s: barge-in
    rec.clear_outbound()
    assert len(rec._outbound) == 1
    assert len(rec._outbound[0][1]) == SAMPLE_RATE // 2
    rec.add_outbound(LOUD * 800)
    assert rec._outbound[-1][0] == int(1.5 * SAMPLE_RATE)


def test_captions_align_to_audio(tmp_path):
    rec = _recorder(tmp_path)
    rec.add_inbound(SILENCE * (3 * SAMPLE_RATE))
    rec.note_user_turn(2.0)
    rec.caption("user", "I want to quit smoking")
    rec.caption("agent", "That is a good goal.")
    rec.add_outbound(LOUD * SAMPLE_RATE)
    rec.add_outbound(LOUD * SAMPLE_RATE)  # second clause of the same reply
    by_role = {c["role"]: c for c in rec._captions}
    assert by_role["user"]["t"] == 1.0
    assert by_role["agent"]["t"] == 3.0
    assert len(rec._captions) == 2


def test_save_writes_private_stereo_wav_and_captions(tmp_path):
    rec = _recorder(tmp_path)
    rec.add_inbound(LOUD * SAMPLE_RATE + SILENCE * SAMPLE_RATE)
    rec.caption("agent", "Hello")
    rec.add_outbound(LOUD * SAMPLE_RATE)
    path = rec.save()
    assert path is not None and path.read_bytes()[:4] == b"RIFF"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with wave.open(str(path)) as w:
        assert (w.getnchannels(), w.getframerate(), w.getnframes()) == (2, SAMPLE_RATE, 3 * SAMPLE_RATE)
        frames = w.readframes(w.getnframes())
    first_left, first_right = (int.from_bytes(frames[i : i + 2], "little", signed=True) for i in (0, 2))
    assert abs(first_left) > 1000  # caller loud at start
    assert first_right == 0  # agent silent until it speaks
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["captions"] == [{"t": 2.0, "role": "agent", "text": "Hello"}]
    assert rec.save() == path  # idempotent


def test_under_one_second_is_not_saved(tmp_path):
    rec = _recorder(tmp_path)
    rec.add_inbound(SILENCE * 100)
    assert rec.save() is None
    assert list(tmp_path.iterdir()) == []


def test_recording_is_capped(tmp_path):
    rec = _recorder(tmp_path, seconds=2)
    rec.add_inbound(SILENCE * (5 * SAMPLE_RATE))
    rec.add_outbound(LOUD * SAMPLE_RATE)
    assert rec.clock == 2 * SAMPLE_RATE
    # Agent audio that would start after the cap is dropped, not queued.
    assert rec._out_end == 0
