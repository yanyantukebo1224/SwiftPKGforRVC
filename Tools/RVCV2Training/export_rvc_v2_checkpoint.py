#!/usr/bin/env python3
"""Convert a conventional RVC v2 F0 .pth checkpoint into RVCKit's ONNX bundle.

This script intentionally accepts only v2 + F0 checkpoints. The HuBERT, RMVPE,
and spectrogram feature models are reused from a previously exported RVCKit bundle.
"""
from __future__ import annotations
import argparse
import json
import shutil
import sys
from pathlib import Path

import onnx
import torch
import torch.nn as nn


def require_flat_file(root: Path, filename: str, label: str) -> Path:
    """Resolve a bundle asset without allowing paths outside its root."""
    if (
        not isinstance(filename, str)
        or not filename
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or Path(filename).name != filename
    ):
        raise ValueError(f"Invalid {label} filename in feature bundle: {filename!r}")
    path = root / filename
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"Missing or empty {label} file: {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rvc-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--feature-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speaker-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    sys.path.insert(0, str(args.rvc_root.resolve()))
    from infer.module.models import SynthesizerTrnMs768NSFsid

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("version", "v1") != "v2" or int(checkpoint.get("f0", 1)) != 1:
        raise ValueError("Only RVC v2 F0 checkpoints are supported by this exporter.")
    config_json = json.loads(args.config.read_text())
    data_cfg = config_json["data"]
    model_config = list(checkpoint["config"])
    weight = checkpoint["weight"]
    speaker_count = int(weight["emb_g.weight"].shape[0])
    if not 0 <= args.speaker_id < speaker_count:
        raise ValueError(f"speaker-id must be in [0, {speaker_count - 1}]")
    model_config[-3] = speaker_count

    sample_rate = int(model_config[-1])
    if sample_rate != int(data_cfg["sampling_rate"]):
        raise ValueError("Checkpoint sample rate and supplied config do not match.")
    hop_length = int(data_cfg["hop_length"])
    filter_length = int(data_cfg["filter_length"])
    segment_samples = int(config_json["train"]["segment_size"])
    if hop_length <= 0 or filter_length <= 0 or filter_length % 2:
        raise ValueError("Config hop_length and even filter_length must be positive.")
    if segment_samples <= 0 or segment_samples % hop_length:
        raise ValueError("Training segment_size must be positive and divisible by hop_length.")
    frames = segment_samples // hop_length
    spec_channels = filter_length // 2 + 1

    model = SynthesizerTrnMs768NSFsid(*model_config, is_half=False).eval()
    model.load_state_dict(weight, strict=False)
    del model.enc_q
    model.eval().float()
    if hasattr(model, "remove_weight_norm"):
        model.remove_weight_norm()

    embedding = model.emb_g.weight[args.speaker_id].detach().float().cpu()
    speaker_dim = int(embedding.numel())
    latent_channels = int(model.inter_channels)

    class InferenceGraph(nn.Module):
        def __init__(self, generator):
            super().__init__()
            self.generator = generator

        def forward(self, phone, phone_lengths, pitch, pitchf, speaker_embedding, latent_noise):
            g = speaker_embedding.reshape(1, -1, 1)
            m_p, logs_p, x_mask = self.generator.enc_p(phone, pitch, phone_lengths)
            z_p = (m_p + torch.exp(logs_p) * latent_noise * 0.66666) * x_mask
            z = self.generator.flow(z_p, x_mask, g=g, reverse=True)
            return self.generator.dec(z * x_mask, pitchf, g=g)

    torch.manual_seed(args.seed)
    phone = torch.zeros(1, frames, 768, dtype=torch.float32)
    phone_lengths = torch.tensor([frames], dtype=torch.int64)
    pitch = torch.ones(1, frames, dtype=torch.int64)
    pitchf = torch.full((1, frames), 180.0, dtype=torch.float32)
    noise = torch.zeros(1, latent_channels, frames, dtype=torch.float32)

    args.output.mkdir(parents=True, exist_ok=True)
    feature_manifest = json.loads((args.feature_bundle / "bundle.json").read_text())
    if int(feature_manifest["sample_rate"]) != sample_rate:
        raise ValueError("Feature bundle sample rate does not match the imported RVC checkpoint.")
    feature_models = feature_manifest["feature_models"]
    required_feature_keys = ["hubert", "rmvpe_mel", "rmvpe_network", "spectrogram"]
    if not isinstance(feature_models, dict) or any(
        not isinstance(feature_models.get(key), str) for key in required_feature_keys
    ):
        raise ValueError("Feature bundle manifest is missing required model filenames.")
    for key in required_feature_keys:
        source = require_flat_file(args.feature_bundle, feature_models[key], key)
        shutil.copy2(source, args.output / source.name)
    for name in ["hubert_v2.json", "rmvpe.json", "rvc_spectrogram.json"]:
        source = args.feature_bundle / name
        if source.exists():
            if not source.is_file():
                raise ValueError(f"Feature metadata is not a regular file: {source}")
            shutil.copy2(source, args.output / name)

    model_path = args.output / "rvc_v2_inference.onnx"
    torch.onnx.export(
        InferenceGraph(model).eval(),
        (phone, phone_lengths, pitch, pitchf, embedding.reshape(1, -1), noise),
        str(model_path),
        input_names=["phone", "phone_lengths", "pitch", "pitchf", "speaker_embedding", "latent_noise"],
        output_names=["waveform"],
        dynamic_axes={
            "phone": {1: "frames"},
            "phone_lengths": {0: "batch"},
            "pitch": {1: "frames"},
            "pitchf": {1: "frames"},
            "latent_noise": {2: "frames"},
            "waveform": {2: "audio_samples"},
        },
        opset_version=17,
        export_params=True,
        do_constant_folding=True,
    )
    graph = onnx.load(str(model_path))
    from onnxconverter_common import float16
    inference_precision = "fp32-fallback"
    try:
        compact_graph = float16.convert_float_to_float16(
            graph,
            keep_io_types=True,
            disable_shape_infer=True,
        )
        onnx.checker.check_model(compact_graph)
        onnx.save(compact_graph, str(model_path))
        inference_precision = "fp16-weights-fp32-io"
    except Exception as error:
        print(f"FP16 conversion unavailable; keeping FP32 generator: {error}")
    embedding.detach().cpu().numpy().astype("<f4").tofile(args.output / "speaker_embedding_initial.f32")

    metadata = {
        "format": "SwiftPKGforRVC.RVCv2SpeakerAdaptation",
        "format_version": 1,
        "rvc_architecture": "SynthesizerTrnMs768NSFsid",
        "sample_rate": sample_rate,
        "hop_length": hop_length,
        "feature_dimension": 768,
        "speaker_embedding_dimension": speaker_dim,
        "latent_channels": latent_channels,
        "spectrogram_channels": spec_channels,
        "segment_samples": segment_samples,
        "segment_frames": frames,
        "inference_model": "rvc_v2_inference.onnx",
        "inference_precision": inference_precision,
        "speaker_embedding_initial": "speaker_embedding_initial.f32",
        "feature_models": feature_models,
        "source_checkpoint": args.checkpoint.name,
        "speaker_id": args.speaker_id,
        "training_mode": "imported_rvc_v2_checkpoint",
    }
    (args.output / "bundle.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
