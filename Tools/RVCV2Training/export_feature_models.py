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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rvc-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    export_hubert(args.rvc_root, args.output)
    export_rmvpe(args.rvc_root, args.output)
    print("Exported HuBERT v2 INT8 and RMVPE ONNX feature models.")


if __name__ == "__main__":
    main()
