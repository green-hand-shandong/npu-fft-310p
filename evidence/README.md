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

