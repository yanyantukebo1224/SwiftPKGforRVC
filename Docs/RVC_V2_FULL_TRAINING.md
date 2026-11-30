# Full RVC v2 training

RVCKit now distinguishes two training paths:

- **Full RVC v2 training**: the upstream RVC implementation trains the generator and multi-period discriminator with adversarial, feature-matching, mel, and KL losses. This is the quality-oriented training path.
- **On-device adaptation**: the ONNX Runtime graph updates a small speaker-conditioning vector on iPad. It is a low-memory personalization path, not a replacement for full RVC training.

## Run full training

The full trainer is delegated to the upstream RVC implementation rather than approximated in a custom ONNX graph. This keeps model architecture, optimizer behavior, discriminator, and losses aligned with upstream.

    python Tools/RVCV2Training/run_full_rvc_v2_training.py \
      --rvc-root ./Retrieval-based-Voice-Conversion-WebUI \
      --dataset ./my_voice_dataset \
      --experiment my_voice_v2 \
      --sample-rate 40000 \
      --device cuda \
      --gpu-id 0 \
      --batch-size 4 \
      --epochs 200

Before running, install the official RVC dependencies and download the matching official v2 F0 generator/discriminator checkpoints into `assets/pretrained_v2` in the RVC checkout:
- `f0G40k.pth` and `f0D40k.pth` for 40 kHz;
- `f0G48k.pth` and `f0D48k.pth` for 48 kHz.

The runner performs upstream preprocessing, RMVPE F0 extraction, HuBERT v2 feature extraction, official `train/train.py` GAN training, and retrieval-index construction. It writes a run report inside `logs/<experiment>/`. The upstream trainer's normal checkpoint/resume behavior is retained. Use `--skip-preprocess`, `--skip-f0`, `--skip-hubert`, or `--skip-index` only when the corresponding artifacts already exist and are valid.

For CUDA training, use a compatible CUDA/PyTorch environment. CPU mode is supported by upstream RVC but is much slower. The runner does not upload voice recordings.

## Import the trained model into RVCKit

After full training, locate the exported inference-ready small model in the RVC experiment's weights output. Convert a standard v2 F0 checkpoint with:

    python Tools/RVCV2Training/export_rvc_v2_checkpoint.py \
      --rvc-root ./Retrieval-based-Voice-Conversion-WebUI \
      --checkpoint ./path/to/trained_model.pth \
      --config ./Retrieval-based-Voice-Conversion-WebUI/configs/v2/40k.json \
      --feature-bundle ./path/to/rvc-v2-feature-bundle \
      --output ./RVCKitModel \
      --speaker-id 0

The feature bundle must use the same sample rate. The resulting RVCKit bundle contains the ONNX generator, HuBERT, RMVPE, spectrogram frontend, metadata, and speaker embedding. It can then be imported into an iPad app that links the RVCKit inference runtime.

## iPad expectations

The current iPad training graph is intentionally a small adaptation mode. Full RVC GAN training is computationally heavy and requires both a generator and discriminator plus optimizer state; the upstream trainer is the reference implementation for that full run. The iPad-first path is full-model inference plus optional lightweight on-device adaptation. Do not label the iPad adaptation as full RVC training.
