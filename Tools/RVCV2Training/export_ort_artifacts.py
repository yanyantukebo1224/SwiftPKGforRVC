#!/usr/bin/env python3
"""Export a memory-bounded RVC v2 speaker-adaptation training bundle.

Uses the official RVC v2 SynthesizerTrnMs768NSFsid architecture. Only one
new 256-D speaker-conditioning vector is trainable; pretrained generator
weights are frozen. The objective is waveform L1 plus the official RVC KL
term. This is not the full multi-period-discriminator GAN trainer.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rvc-root", required=True, type=Path)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--pretrained-g", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--segment-samples", type=int, default=12800)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--kl-weight", type=float, default=1.0)
    return p.parse_args()

def main():
    args = parse_args()
    sys.path.insert(0, str(args.rvc_root.resolve()))
    from infer.module.models import SynthesizerTrnMs768NSFsid
    from train.losses import kl_loss

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    cfg = json.loads(args.config.read_text())
    data_cfg, model_cfg = cfg["data"], cfg["model"]
    sr = int(data_cfg["sampling_rate"])
    hop = int(data_cfg["hop_length"])
    if args.segment_samples % hop:
        raise ValueError("segment-samples must be divisible by the RVC hop length")
    frames = args.segment_samples // hop
    spec_channels = int(data_cfg["filter_length"]) // 2 + 1
    feature_dim = 768
    speaker_dim = int(model_cfg["gin_channels"])

    generator = SynthesizerTrnMs768NSFsid(
        spec_channels, frames, **model_cfg, is_half=False, sr=sr
    ).eval()
    checkpoint = torch.load(args.pretrained_g, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    incompatible = generator.load_state_dict(state, strict=False)
    bad_missing = [k for k in incompatible.missing_keys if not k.startswith("emb_g.")]
    bad_unexpected = list(incompatible.unexpected_keys)
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"Pretrained G/config mismatch: missing={bad_missing[:12]}, "
            f"unexpected={bad_unexpected[:12]}"
        )
    if generator.emb_g.weight.shape[1] != speaker_dim:
        raise RuntimeError("Unexpected RVC speaker embedding dimension")

    # A new RVC speaker row, initialized from the pretrained speaker table.
    initial_embedding = generator.emb_g.weight.detach().float().mean(dim=0).clone()
    for parameter in generator.parameters():
        parameter.requires_grad_(False)

    class TrainGraph(nn.Module):
        def __init__(self, g, initial, kl_scale, segment_frames):
            super().__init__()
            self.g = g
            self.speaker_embedding = nn.Parameter(initial.clone())
            self.kl_scale = float(kl_scale)
            self.segment_frames = int(segment_frames)

        def forward(self, phone, phone_lengths, pitch, pitchf, spec,
                    spec_lengths, wave, latent_noise):
            g = self.speaker_embedding.reshape(1, -1, 1)
            m_p, logs_p, _ = self.g.enc_p(phone, pitch, phone_lengths)
            y_mask = (
                torch.arange(spec.size(2), device=spec.device)[None, :]
                < spec_lengths[:, None]
            ).unsqueeze(1).to(spec.dtype)
            q = self.g.enc_q.pre(spec) * y_mask
            q = self.g.enc_q.enc(q, y_mask, g=g)
            stats = self.g.enc_q.proj(q) * y_mask
            m_q, logs_q = torch.split(stats, self.g.inter_channels, dim=1)
            z = (m_q + latent_noise * torch.exp(logs_q)) * y_mask
            z_p = self.g.flow(z, y_mask, g=g)
            z_part = z[:, :, :self.segment_frames]
            f0_part = pitchf[:, :self.segment_frames]
            prediction = self.g.dec(z_part, f0_part, g=g)
            target = wave[:, :, :prediction.shape[-1]]
            reconstruction = F.l1_loss(prediction, target)
            kl = kl_loss(z_p, logs_q, m_p, logs_p, y_mask)
            return (reconstruction + self.kl_scale * kl).reshape(1), self.speaker_embedding

    class InferenceGraph(nn.Module):
        def __init__(self, g):
            super().__init__()
            self.g = g

        def forward(self, phone, phone_lengths, pitch, pitchf,
                    speaker_embedding, latent_noise):
            g = speaker_embedding.reshape(1, -1, 1)
            m_p, logs_p, x_mask = self.g.enc_p(phone, pitch, phone_lengths)
            z_p = (m_p + torch.exp(logs_p) * latent_noise * 0.66666) * x_mask
            z = self.g.flow(z_p, x_mask, g=g, reverse=True)
            return self.g.dec(z * x_mask, pitchf, g=g)

    args.output.mkdir(parents=True, exist_ok=True)
    train_graph = TrainGraph(generator, initial_embedding, args.kl_weight, frames).eval()
    infer_graph = InferenceGraph(generator).eval()
    phone = torch.zeros(1, frames, feature_dim, dtype=torch.float32)
    phone_lengths = torch.tensor([frames], dtype=torch.int64)
    pitch = torch.ones(1, frames, dtype=torch.int64)
    pitchf = torch.full((1, frames), 180.0, dtype=torch.float32)
    spec = torch.zeros(1, spec_channels, frames, dtype=torch.float32)
    spec_lengths = torch.tensor([frames], dtype=torch.int64)
    wave = torch.zeros(1, 1, args.segment_samples, dtype=torch.float32)
    latent_noise = torch.zeros(1, int(model_cfg["inter_channels"]), frames)

    train_path = args.output / "training_forward.onnx"
    torch.onnx.export(
        train_graph,
        (phone, phone_lengths, pitch, pitchf, spec, spec_lengths, wave, latent_noise),
        str(train_path),
        input_names=["phone", "phone_lengths", "pitch", "pitchf",
                     "spec", "spec_lengths", "wave", "latent_noise"],
        output_names=["loss", "speaker_embedding"],
        opset_version=17,
        export_params=True,
        do_constant_folding=False,
        training=torch.onnx.TrainingMode.TRAINING,
        keep_initializers_as_inputs=True,
    )

    onnx_model = onnx.load(str(train_path))
    initializer_names = {item.name for item in onnx_model.graph.initializer}
    trainable = [name for name in initializer_names if name.endswith("speaker_embedding")]
    if len(trainable) != 1:
        raise RuntimeError(f"Expected one trainable speaker_embedding, found {trainable}")
    import onnxruntime.training.onnxblock as onnxblock
    from onnxruntime.training import artifacts

    class PrecomputedLoss(onnxblock.Block):
        def build(self, loss_tensor, *unused):
            return loss_tensor

    artifacts.generate_artifacts(
        onnx_model,
        requires_grad=trainable,
        frozen_params=sorted(initializer_names - set(trainable)),
        loss=PrecomputedLoss(),
        optimizer=artifacts.OptimType.AdamW,
        artifact_directory=str(args.output / "ort_training"),
        additional_output_names=["speaker_embedding"],
    )

    # Match the upstream inference path: fold weight-normalization parameters before export.
    generator.remove_weight_norm()
    infer_graph = InferenceGraph(generator).eval()

    infer_path = args.output / "rvc_v2_inference.onnx"
    torch.onnx.export(
        infer_graph,
        (phone, phone_lengths, pitch, pitchf,
         initial_embedding.reshape(1, speaker_dim), latent_noise),
        str(infer_path),
        input_names=["phone", "phone_lengths", "pitch", "pitchf",
                     "speaker_embedding", "latent_noise"],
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

    # Keep the model's external tensor interface FP32 while storing the large
    # convolution and projection weights as FP16 for iPad/CoreML deployment.
    from onnxconverter_common import float16
    inference_precision = "fp32-fallback"
    inference_graph = onnx.load(str(infer_path))
    try:
        compact_graph = float16.convert_float_to_float16(
            inference_graph,
            keep_io_types=True,
            disable_shape_infer=True,
        )
        onnx.checker.check_model(compact_graph)
        onnx.save(compact_graph, str(infer_path))
        inference_precision = "fp16-weights-fp32-io"
    except Exception as error:
        print(f"FP16 conversion unavailable; keeping FP32 generator: {error}")

    initial_embedding.detach().cpu().numpy().astype("<f4").tofile(
        args.output / "speaker_embedding_initial.f32"
    )
    metadata = {
        "format": "SwiftPKGforRVC.RVCv2SpeakerAdaptation",
        "format_version": 1,
        "rvc_architecture": "SynthesizerTrnMs768NSFsid",
        "sample_rate": sr,
        "hop_length": hop,
        "feature_dimension": feature_dim,
        "speaker_embedding_dimension": speaker_dim,
        "latent_channels": int(model_cfg["inter_channels"]),
        "spectrogram_channels": spec_channels,
        "segment_samples": args.segment_samples,
        "segment_frames": frames,
        "trainable_parameters": speaker_dim,
        "trainable_parameter_name": trainable[0],
        "objective": "waveform_l1 + official_rvc_kl",
        "inference_model": "rvc_v2_inference.onnx",
        "inference_precision": inference_precision,
        "speaker_embedding_initial": "speaker_embedding_initial.f32",
        "feature_models": {
            "hubert": "hubert_v2_int8.onnx",
            "rmvpe_mel": "rmvpe_mel.onnx",
            "rmvpe_network": "rmvpe_e2e.onnx",
            "spectrogram": "rvc_spectrogram.onnx"
        },
        "optimizer": "AdamW",
        "frozen": "all pretrained generator weights",
        "note": "Lightweight speaker-conditioning adaptation; not full RVC GAN training.",
    }
    (args.output / "bundle.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (args.output / "README.txt").write_text(
        "RVC v2 speaker adaptation bundle\n"
        "Only the speaker-conditioning vector is trainable. Pretrained RVC v2 "
        "generator weights are frozen. Training uses waveform L1 plus the official "
        "RVC KL term; the multi-period discriminator, feature-matching and mel "
        "losses are omitted to bound device memory. Output is a speaker vector for "
        "the bundled RVC inference graph, not a standard standalone .pth checkpoint.\n"
    )
    print(json.dumps(metadata, indent=2))

if __name__ == "__main__":
    main()
