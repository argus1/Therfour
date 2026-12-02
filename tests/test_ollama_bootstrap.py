"""Local GGUF bootstrap follows Ollama's current blob/create API."""

from __future__ import annotations

import hashlib
import json

import httpx
import pytest

from app.services.ollama_bootstrap import register_model


@pytest.mark.asyncio
@pytest.mark.parametrize("blob_exists", [False, True])
async def test_register_model_uses_blob_and_files_api(tmp_path, blob_exists: bool) -> None:
    gguf = tmp_path / "test.gguf"
    contents = b"GGUF test fixture"
    gguf.write_bytes(contents)
    digest = "sha256:" + hashlib.sha256(contents).hexdigest()
    uploaded = []
    creates = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/api/blobs/{digest}":
            if request.method == "HEAD":
                return httpx.Response(200 if blob_exists else 404)
            assert request.method == "POST"
            uploaded.append(await request.aread())
            assert request.headers["content-length"] == str(len(contents))
            return httpx.Response(201)
        assert request.url.path == "/api/create"
        payload = json.loads(await request.aread())
        creates.append(payload)
        if "files" not in payload or "model" not in payload:
            return httpx.Response(400, json={"error": "model and files are required"})
        return httpx.Response(200, content='{"status":"success"}\n')

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await register_model("http://ollama:11434", "test:latest", gguf, client)
    assert uploaded == ([] if blob_exists else [contents])
    assert creates == [{"model": "test:latest", "files": {"test.gguf": digest}, "stream": True}]


@pytest.mark.asyncio
async def test_missing_model_never_contacts_ollama(tmp_path) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("No API calls should be made for a missing file")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(FileNotFoundError):
            await register_model("http://ollama:11434", "test:latest", tmp_path / "missing.gguf", client)


@pytest.mark.asyncio
async def test_blob_lookup_error_is_not_treated_as_missing(tmp_path) -> None:
    gguf = tmp_path / "test.gguf"
    gguf.write_bytes(b"GGUF")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(500))) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await register_model("http://ollama:11434", "test:latest", gguf, client)


@pytest.mark.asyncio
async def test_create_stream_error_is_reported(tmp_path) -> None:
    gguf = tmp_path / "test.gguf"
    gguf.write_bytes(b"GGUF")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(200)
        return httpx.Response(200, content='{"error":"invalid GGUF"}\n')

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RuntimeError, match="invalid GGUF"):
            await register_model("http://ollama:11434", "test:latest", gguf, client)