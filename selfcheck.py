#!/usr/bin/env python3
"""自检工具：NPU FFT/STFT vs CPU 原生 torch 的公开可复现对拍。

在 310P 容器内运行：
    python selfcheck.py              # NPU vs CPU 对拍
    python selfcheck.py --cpu        # 纯 CPU 自检（任何机器可跑）

覆盖：pow2 FFT、stft（mel 参数）、hann_window、istft 往返（若本模块含 istft）。
所有阈值与 PR #11134 的测试一致（rel < 5e-4）。
"""

import argparse
import sys

import torch

sys.path.insert(0, ".")
import npu_fft

TOL = 5e-4
PAIR = lambda t: torch.view_as_real(t.resolve_conj()) if t.is_complex() else t


def cpu_mode():
    dev = "cpu"
    torch.manual_seed(0)
    ok = True

    # pow2 FFT
    x = torch.randn(2, 3, 1024)
    got = PAIR(npu_fft.fft_pow2(x))
    want = PAIR(torch.fft.fft(x))
    rel = (got - want).abs().max().item() / want.abs().max().item()
    print(f"[{'OK' if rel < TOL else 'FAIL'}] fft_pow2 vs torch.fft.fft: rel={rel:.2e}")
    ok &= rel < TOL

    # stft mel 参数
    wav = torch.randn(1, 22050) * 0.1
    kw = dict(
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        center=True,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
    )
    got = PAIR(npu_fft.stft(wav, window=npu_fft.hann_window(1024), **kw))
    want = PAIR(
        torch.stft(wav, window=torch.hann_window(1024), return_complex=True, **kw)
    )
    rel = (got - want).abs().max().item() / want.abs().max().item()
    print(f"[{'OK' if rel < TOL else 'FAIL'}] stft mel params: rel={rel:.2e}")
    ok &= rel < TOL

    # istft（若模块含）
    if hasattr(npu_fft, "istft"):
        spec = torch.stft(
            wav,
            n_fft=1024,
            hop_length=256,
            window=torch.hann_window(1024),
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        got = npu_fft.istft(
            spec,
            n_fft=1024,
            hop_length=256,
            window=npu_fft.hann_window(1024),
            center=True,
        )
        want = torch.istft(
            spec,
            n_fft=1024,
            hop_length=256,
            window=torch.hann_window(1024),
            center=True,
        )
        rel = (got - want).abs().max().item() / max(want.abs().max().item(), 1e-9)
        print(f"[{'OK' if rel < TOL else 'FAIL'}] istft: rel={rel:.2e}")
        ok &= rel < TOL

    print("SELFCHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def npu_mode():

    torch.npu.config.allow_internal_format = False
    torch.npu.set_compile_mode(jit_compile=False)
    dev = "npu:0"
    torch.manual_seed(0)
    ok = True

    x = torch.randn(2, 3, 1024, device=dev)
    got = PAIR(npu_fft.fft_pow2(x))
    want = PAIR(torch.fft.fft(x.cpu()).to(dev))
    rel = (got - want).abs().max().item() / want.abs().max().item()
    print(f"[{'OK' if rel < TOL else 'FAIL'}] fft_pow2 (NPU): rel={rel:.2e}")
    ok &= rel < TOL

    wav = (torch.randn(2, 24000 * 15) * 0.1).to(dev)
    kw = dict(
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        center=True,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
    )
    win = npu_fft.hann_window(1024, device=dev)
    got = PAIR(npu_fft.stft(wav, window=win, **kw))
    want = PAIR(
        torch.stft(
            wav.cpu(), window=torch.hann_window(1024), return_complex=True, **kw
        ).to(dev)
    )
    rel = (got - want).abs().max().item() / want.abs().max().item()
    print(f"[{'OK' if rel < TOL else 'FAIL'}] stft 15s x2 (NPU): rel={rel:.2e}")
    ok &= rel < TOL

    print("SELFCHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true", help="force CPU self-check")
    args = ap.parse_args()
    if args.cpu or not torch.npu.is_available():
        sys.exit(cpu_mode())
    sys.exit(npu_mode())
