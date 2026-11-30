"""Strict model smoke orchestration: no GPU or model downloads needed."""

import json
import subprocess
from unittest.mock import Mock

import pytest

from scripts import validate_cuda_stack as validation


@pytest.fixture
def arguments(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    for name in ("model.bin", "config.json", "tokenizer.json"):
        (model / name).write_text("{}")
    audio = tmp_path / "reference.wav"
    audio.write_bytes(b"test input")
    return ["--whisper-model", str(model), "--reference-audio", str(audio),
            "--reference-text", "Synthetic test input.", "--results-dir", str(tmp_path / "results")]


def test_missing_tokenizer_blocks_before_model_load(arguments, monkeypatch, tmp_path):
    (tmp_path / "model/tokenizer.json").unlink()
    probe = Mock()
    monkeypatch.setattr(validation, "run_cuda_compatibility_check", probe)
    with pytest.raises(SystemExit) as exc:
        validation.main(arguments)
    assert exc.value.code == 2
    probe.assert_not_called()


def test_incompatible_runtime_does_not_attempt_smoke(arguments, monkeypatch, tmp_path):
    monkeypatch.setattr(validation, "run_cuda_compatibility_check", lambda: {"compatible_for_shared_cuda": False})
    run = Mock()
    monkeypatch.setattr(validation.subprocess, "run", run)
    assert validation.main(arguments) == 1
    run.assert_not_called()
    assert (tmp_path / "results/compatibility.json").is_file()


@pytest.mark.parametrize("result", [subprocess.CompletedProcess([], -6, "", "cuDNN missing"),
                                   subprocess.TimeoutExpired("worker", 600), OSError("missing Python")])
def test_smoke_failure_is_logged_and_stale_success_removed(arguments, monkeypatch, tmp_path, result):
    monkeypatch.setattr(validation, "run_cuda_compatibility_check", lambda: {"compatible_for_shared_cuda": True})
    run = Mock(side_effect=result) if isinstance(result, Exception) else Mock(return_value=result)
    monkeypatch.setattr(validation.subprocess, "run", run)
    output = tmp_path / "results"
    output.mkdir()
    (output / "smoke.json").write_text('{"stale":true}')
    assert validation.main(arguments) == 1
    assert not (output / "smoke.json").exists()
    assert (output / "smoke.log").read_text().strip()


def test_success_executes_same_interpreter_with_bounded_worker(arguments, monkeypatch, tmp_path):
    monkeypatch.setattr(validation, "run_cuda_compatibility_check", lambda: {"compatible_for_shared_cuda": True})

    def run(command, **kwargs):
        assert command[0] == validation.sys.executable
        assert command[-1] == "--worker"
        assert kwargs["timeout"] == 600
        (tmp_path / "results/smoke.json").write_text(json.dumps({"fallback_used": False}))
        return subprocess.CompletedProcess(command, 0, "passed", "")

    monkeypatch.setattr(validation.subprocess, "run", run)
    assert validation.main(arguments) == 0