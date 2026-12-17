from __future__ import annotations

import time

from tests.conftest import make_wav_bytes


def test_health_and_system_info(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
    assert "X-Request-Id" in r.headers

    # Before loading a model, readyz returns 503
    r_ready = client.get("/readyz")
    assert r_ready.status_code == 503
    assert r_ready.json()["ready"] is False

    info = client.get("/v1/system/info")
    assert info.status_code == 200
    data = info.json()
    assert data["default_model"] == "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    assert data["hf_endpoint"] == "https://hf-mirror.com"
    assert data["model_loaded"] is False


def test_full_model_voice_and_openai_speech_flow(client):
    # 1. List models: default Qwen3-TTS 0.6B should be present
    models_resp = client.get("/v1/models")
    assert models_resp.status_code == 200
    models_data = models_resp.json()
    ids = [m["id"] for m in models_data["data"]]
    assert "Qwen/Qwen3-TTS-12Hz-0.6B-Base" in ids

    # 2. Download default model from China mirror (mocked engine simulates instant download)
    dl_resp = client.post(
        "/v1/models/download",
        json={
            "repo_id": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            "source": "mirror",
            "auto_load": True,
        },
    )
    assert dl_resp.status_code == 202
    task_id = dl_resp.json()["task_id"]

    # Poll until completed
    final_status = None
    for _ in range(30):
        st = client.get(f"/v1/models/downloads/{task_id}")
        assert st.status_code == 200
        final_status = st.json()["status"]
        if final_status in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert final_status == "completed"

    # Readiness should now be 200
    assert client.get("/readyz").status_code == 200

    # 3. Upload a 30-second voice sample and verify auto-clipping + x-vector / icl mode
    wav_bytes = make_wav_bytes(duration_sec=30.0, silence_prefix=5.0, silence_suffix=5.0)
    create_resp = client.post(
        "/v1/voices",
        files={"file": ("narrator.wav", wav_bytes, "audio/wav")},
        data={
            "name": "主播小千",
            "description": "温暖中文播音音色",
            "language": "Chinese",
            "ref_text": "这是一段用于测试语音克隆的参考文本。",
            "auto_clip": "true",
            "target_clip_seconds": "10",
        },
    )
    assert create_resp.status_code == 201
    voice = create_resp.json()
    voice_id = voice["id"]
    assert voice["name"] == "主播小千"
    assert voice["clone_mode"] == "icl"
    assert 9.5 <= voice["clip_duration"] <= 10.5
    assert 29.5 <= voice["original_duration"] <= 30.5

    # Sample endpoint should return WAV
    sample_resp = client.get(f"/v1/voices/{voice_id}/sample")
    assert sample_resp.status_code == 200
    assert sample_resp.headers["content-type"].startswith("audio/wav")

    # 4. Synthesize via OpenAI-compatible POST /v1/audio/speech (referencing voice by ID)
    speech_resp = client.post(
        "/v1/audio/speech",
        json={
            "model": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            "input": "你好，欢迎使用千问三语音克隆服务！",
            "voice": voice_id,
            "response_format": "wav",
            "speed": 1.0,
            "language": "Chinese",
        },
    )
    assert speech_resp.status_code == 200
    assert speech_resp.headers["content-type"].startswith("audio/wav")
    assert float(speech_resp.headers["X-Audio-Duration"]) > 0.5
    assert speech_resp.headers["X-Voice-Id"] == voice_id
    assert len(speech_resp.content) > 1000

    # 5. Also supports lookup by voice name and native /v1/tts/synthesize endpoint
    native_resp = client.post(
        "/v1/tts/synthesize",
        json={
            "text": "Hello from native endpoint!",
            "voice_id": "主播小千",
            "language": "English",
            "response_format": "flac",
            "speed": 1.1,
        },
    )
    assert native_resp.status_code == 200
    assert native_resp.headers["content-type"].startswith("audio/flac")

    # 6. Update voice to clear ref_text -> switches to x_vector mode
    patch_resp = client.patch(f"/v1/voices/{voice_id}", json={"ref_text": ""})
    assert patch_resp.status_code == 200
    assert patch_resp.json()["clone_mode"] == "x_vector"

    # 6b. Enhance voice clip via POST /v1/voices/{voice_id}/enhance
    enhance_resp = client.post(f"/v1/voices/{voice_id}/enhance")
    assert enhance_resp.status_code == 200
    assert enhance_resp.json()["id"] == voice_id
    assert "X-Enhancer-Backend" in enhance_resp.headers

    # 7. Delete voice
    del_resp = client.delete(f"/v1/voices/{voice_id}")
    assert del_resp.status_code == 204
    assert client.get(f"/v1/voices/{voice_id}").status_code == 404


def test_bearer_api_key_auth(authed_client):
    # /healthz remains unauthenticated for container probes
    assert authed_client.get("/healthz").status_code == 200

    # /v1/* rejects missing/wrong API key
    assert authed_client.get("/v1/voices").status_code == 401
    assert (
        authed_client.get("/v1/voices", headers={"Authorization": "Bearer wrong"}).status_code
        == 401
    )

    # Accepts valid Bearer token or X-API-Key
    ok1 = authed_client.get(
        "/v1/voices",
        headers={"Authorization": "Bearer secret-test-key-123"},
    )
    assert ok1.status_code == 200

    ok2 = authed_client.get(
        "/v1/voices",
        headers={"X-API-Key": "secret-test-key-123"},
    )
    assert ok2.status_code == 200
