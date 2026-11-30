#!/usr/bin/env python3
"""Export the official RVC HuBERT v2 and RMVPE feature models to ONNX.

HuBERT is dynamically quantized to INT8 for storage-efficient CPU inference.
RMVPE is split into an ONNX mel frontend and an ONNX pitch network so the
iOS app can process arbitrary audio lengths without reimplementing STFT.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic


def export_hubert(rvc_root: Path, output: Path) -> None:
    sys.path.insert(0, str(rvc_root.resolve()))
    from infer.hubert import HubertModelWithFinalProj, HUBERT_MODEL_PATH

    model = HubertModelWithFinalProj.from_pretrained(
        str(HUBERT_MODEL_PATH),
        local_files_only=True,
        torch_dtype=torch.float32,
    ).eval()

    class HubertV2(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def forward(self, input_values):
            return self.base(
                input_values=input_values,
                attention_mask=None,
                output_hidden_states=False,
                return_dict=True,
            ).last_hidden_state

    wrapper = HubertV2(model).eval()
    example = torch.zeros(1, 32_000, dtype=torch.float32)
    float_path = output / "hubert_v2_fp32.onnx"
    torch.onnx.export(
        wrapper,
        (example,),
        str(float_path),
        input_names=["input_values"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "input_values": {1: "audio_samples"},
            "last_hidden_state": {1: "feature_frames"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    quantized_path = output / "hubert_v2_int8.onnx"
    quantize_dynamic(
        model_input=str(float_path),
        model_output=str(quantized_path),
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    float_path.unlink()
    model = onnx.load(str(quantized_path))
    onnx.checker.check_model(model)
    (output / "hubert_v2.json").write_text(json.dumps({
        "format": "SwiftPKGforRVC.HuBERTv2",
        "sample_rate": 16000,
        "feature_dimension": 768,
        "frame_rate": 50,
        "input": "input_values",
        "output": "last_hidden_state",
        "quantization": "dynamic-int8-matmul-gemm",
        "normalization": "none",
    }, indent=2) + "\n")


def export_rmvpe(rvc_root: Path, output: Path) -> None:
    sys.path.insert(0, str(rvc_root.resolve()))
    from infer.rmvpe import E2E, STFT
    from librosa.filters import mel

    class RMVPEMel(nn.Module):
        def __init__(self):
            super().__init__()
            self.stft = STFT(
                filter_length=1024,
                hop_length=160,
                win_length=1024,
                window="hann",
            )
            basis = mel(
                sr=16000,
                n_fft=1024,
                n_mels=128,
                fmin=30,
                fmax=8000,
                htk=True,
            )
            self.register_buffer("mel_basis", torch.from_numpy(basis).float())

        def forward(self, audio):
            magnitude = self.stft.transform(audio, return_phase=False)
            mel_spec = torch.matmul(self.mel_basis, magnitude)
            return torch.log(torch.clamp(mel_spec, min=1e-5))

    rmvpe_path = rvc_root / "assets" / "rmvpe" / "rmvpe.pt"
    if not rmvpe_path.is_file():
        raise FileNotFoundError(f"Official RMVPE checkpoint missing: {rmvpe_path}")
    checkpoint = torch.load(rmvpe_path, map_location="cpu", weights_only=False)
    network = E2E(4, 1, (2, 2)).eval()
    network.load_state_dict(checkpoint)
    frontend = RMVPEMel().eval()

    mel_path = output / "rmvpe_mel.onnx"
    torch.onnx.export(
        frontend,
        (torch.zeros(1, 64_000, dtype=torch.float32),),
        str(mel_path),
        input_names=["audio"],
        output_names=["mel"],
        dynamic_axes={
            "audio": {1: "audio_samples"},
            "mel": {2: "mel_frames"},
        },
        opset_version=17,
        do_constant_folding=True,
    )

    net_path = output / "rmvpe_e2e.onnx"
    torch.onnx.export(
        network,
        (torch.zeros(1, 128, 128, dtype=torch.float32),),
        str(net_path),
        input_names=["mel"],
        output_names=["salience"],
        dynamic_axes={
            "mel": {2: "mel_frames"},
            "salience": {1: "pitch_frames"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    for path in (mel_path, net_path):
        model = onnx.load(str(path))
        onnx.checker.check_model(model)

    (output / "rmvpe.json").write_text(json.dumps({
        "format": "SwiftPKGforRVC.RMVPE",
        "sample_rate": 16000,
        "fft_size": 1024,
        "hop_length": 160,
        "mel_channels": 128,
        "mel_fmin": 30,
        "mel_fmax": 8000,
        "pitch_bins": 360,
        "voicing_threshold": 0.03,
        "mel_input": "audio",
        "network_input": "mel",
        "network_output": "salience",
    }, indent=2) + "\n")


def export_rvc_spectrogram(output: Path, sample_rate: int, filter_length: int, hop_length: int) -> None:
    class LinearSpectrogram(nn.Module):
        def __init__(self):
            super().__init__()
            n_fft = filter_length
            fourier = np.fft.rfft(np.eye(n_fft), axis=0)
            self.register_buffer("real_basis", torch.from_numpy(fourier.real.copy()).float())
            self.register_buffer("imag_basis", torch.from_numpy(fourier.imag.copy()).float())
            self.register_buffer("window", torch.hann_window(n_fft).float())
            self.pad = (n_fft - hop_length) // 2

        def forward(self, audio):
            padded = torch.nn.functional.pad(audio.unsqueeze(1), (self.pad, self.pad), mode="reflect").squeeze(1)
            frames = padded.unfold(1, filter_length, hop_length).permute(0, 2, 1)
            frames = frames * self.window.reshape(1, -1, 1)
            real = torch.matmul(self.real_basis, frames)
            imag = torch.matmul(self.imag_basis, frames)
            return torch.sqrt(real.square() + imag.square() + 2e-7)

    model = LinearSpectrogram().eval()
    samples = max(filter_length * 4, sample_rate)
    audio = torch.zeros(1, samples, dtype=torch.float32)
    path = output / "rvc_spectrogram.onnx"
    torch.onnx.export(
        model,
        (audio,),
        str(path),
        input_names=["waveform"],
        output_names=["spectrogram"],
        dynamic_axes={
            "waveform": {1: "audio_samples"},
            "spectrogram": {2: "spectrogram_frames"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    (output / "rvc_spectrogram.json").write_text(json.dumps({
        "sample_rate": sample_rate,
        "filter_length": filter_length,
        "hop_length": hop_length,
        "spectrogram_channels": filter_length // 2 + 1,
        "center": False,
        "window": "hann",
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rvc-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-rate", type=int, choices=[40000, 48000], required=True)
    parser.add_argument("--filter-length", type=int, required=True)
    parser.add_argument("--hop-length", type=int, required=True)
    args = parser.parse_args()
    expected_hop = {40000: 400, 48000: 480}[args.sample_rate]
    if args.filter_length != 2048 or args.hop_length != expected_hop:
        raise ValueError(
            f"RVC v2 {args.sample_rate} Hz uses filter_length=2048 and "
            f"hop_length={expected_hop}; received filter_length={args.filter_length}, "
            f"hop_length={args.hop_length}."
        )
    args.output.mkdir(parents=True, exist_ok=True)
    export_hubert(args.rvc_root, args.output)
    export_rmvpe(args.rvc_root, args.output)
    export_rvc_spectrogram(args.output, args.sample_rate, args.filter_length, args.hop_length)
    print("Exported HuBERT v2 INT8, RMVPE, and RVC spectrogram ONNX feature models.")


if __name__ == "__main__":
    main()
