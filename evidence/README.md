# Cold-start Qwen3-TTS Base E2E evidence (vllm-omni PR #11134, head 57032604)

- Image: `quay.io/ascend/vllm-ascend:v0.30.0rc2-310p`
- vLLM-Omni: v0.30.0 + PR #11134 head `57032604`
- Hardware: Atlas 300I Duo, single 310P3 chip, `ASCEND_RT_VISIBLE_DEVICES=0`

## Worker log

Raw server log excerpt: [`mel_log_raw.txt`](./mel_log_raw.txt)

```
[310P-PATCH-APPLIED] talker/codepredictor/builder swaps installed
[FFT-OPS-MEL] NPU mel via npu_fft (310P builder override)
[SpeechE2E] request_id=speech-8681e669a9e4796d stream=false status=ok total_ms=21344.68 response_bytes=245804
```

## Request

- `task_type=Base`, language `zh`, `x_vector_only_mode=true`
- Reference: 10 s Chinese speech (`reference_original.wav`, md5 `1e1f5248259ec29d65681333a7c963d8`)
- Input text: 你好，这是昇腾三一零P上的Qwen3语音合成服务测试。
- Output: `qwen3_tts_base_310p_57032604.wav` — 24 kHz mono 16-bit, 5.12 s, md5 `094c8daa8e22d5e6a8b541f9c3cb9615`

## Public-reference run (head 6e85531a, v0.30 base)

Same image/stack; reference = sherpa-onnx public test audio (Apache-2.0), 30–40 s segment, 10 s slice
(`reference_public_zh_10s.wav`, md5 `ffd746ecc13e54c4e245ed53efbbfde0`).

- Output: `qwen3_tts_public_ref.wav` — 24 kHz mono 16-bit
- Trace: `trace_public_ref.txt`
- Input text: 你好，这是昇腾三一零P上的Qwen3语音合成服务测试，使用公开参考音频。

## Long-utterance run (head 57032604, v0.30 base)

- Input text: 深度学习已经彻底改变了语音合成的质量。...（186 字符，见 PR #11134 comment）
- Output: `qwen3_tts_long_utterance_60s.wav` — 24 kHz mono 16-bit, **34.6 s**, md5 `8cac3bb0...`
- e2el 43.2 s → `audio_rtf = 1.25`（310P3 单芯片, eager, fp16）
- Output completeness: 末帧完整（无截断）；md5 与 trace 同 commit 可追溯


## 0.35 nightly compatibility status (2026-12-14 attempted)

- Image: `quay.io/ascend/vllm-omni:nightly-310p` (vllm-omni 0.35.0rc2.dev69, vllm 0.35.0, vllm-ascend 0.30.0.post2.dev232, **CANN 9.3.0.P253**)
- Result: **cannot run on this host** — torch.npu.is_available() returns False inside the
  container ("Can't get ascend_hal device count"). The nightly's CANN 9.3.0.P253 user-space
  requires a newer host driver than the installed 25.5.1 (ascendhal 7.35.23); the host is a
  shared production machine and the driver cannot be upgraded here.
- Additional 0.35 blockers found and documented for the upstream tracker:
  - Omni platform dispatch resolves to `UnspecifiedOmniPlatform` for the AR worker unless the
    NPU plugin detection runs before the first access
  - `vllm_ascend.sample.sampler` module moved to `worker/v2/sample/` (import shim needed)
  - `torchcodec` is a new required dependency in 0.35
- Evidence therefore stays on the 0.30 pinned stack (the recipe's documented target), which is
  the version this PR's code was developed and verified against. A 0.35 E2E requires a host
  with a matching driver; we can provide the exact reproduce.sh and manifest for whoever runs
  that hardware.

## Receipt on current head (9e0b754f / fft_ops with constant caching, v0.30 base)

- Cold-start Base voice-clone, public reference wav (`reference_public_zh_10s.wav`), seed=42
- Output: `qwen3_tts_receipt_head9e0b754f.wav` — 24 kHz mono 16-bit, **7.12 s**, md5 `47833e7a...`
- Worker trace: `trace_receipt_head9e0b754f.txt` — `[FFT-OPS-MEL] NPU mel via npu_fft` confirmed
- fft_ops includes the lru_cache'd constants (bit-reverse/twiddles/hann) from `c706d20b`
- status=ok, no NaN/clipping; run date 2026-12-16

