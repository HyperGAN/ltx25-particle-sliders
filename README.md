# LTX 2.5 particle sliders

Fresh native owner training uses two GPUs for the full 17-frame, 768 × 512 video
response. The full model configuration has 50,982,032 trainable joint2 shared-net
generator parameters and 65,921 joint2 critic parameters (the archived cycle28
configuration had 59,193,856 and 49,537). Peak VRAM for this release has
yet to be measured. The earlier BF16 training estimates of 48/80 GiB describe
split placement without block checkpointing or offload. [Memory budget](MEMORY.md)

The [isolated CPU preview](backends/ltx25-modern/README.md) uses Particle Sliders
core 0.18.1 and ParticleGAN 0.18.1. It exercises synthetic video-field training,
exact FULL resume and RAW response inference with a framewise Conv2d critic.

The native LTX 2.5 owner package defaults to the joint2 winner
(`particle-joint2-r16-v1`): shared-net rank-16 branches with one width-384 mixing
net, the antisymmetric joint2 critic and Unified v20 on core 0.18.1 and
ParticleGAN 0.18.1. Both video attention layers in every DiT block receive
Q/K/V/O branches. Archived cycle28 paired FULLs and RAWs still resume and load.
Older FULL and RAW artifacts retain their original source-verified product environments. [Native setup and replay](backends/ltx25-native/README.md)

Fresh native owner fits use Export v2 for the RAW at `stop_after`. The owner
fits the correction on frozen training video responses with the original
audio conditioning and gradient checkpointing. The final commit names the
receipt beside the RAW. Use that adapter for sampling. Earlier snapshots and
every FULL keep the training weights, and untagged FULLs retain their
historical export behavior.

The legacy UNI trainer publishes its sample grid with the Diffusers MP4 encoder
and PyAV. Its training receipt and grid manifest record the SHA256 of the
exported LoRA. Use `--no_sample` for a weights-only run.

A sampled UNI run commits `checkpoints/<sha256>/fit.json` and the fitted
adapter before it renders. The fit receipt records the ordered prompts,
paired seed, strengths, geometry, and the distilled or full scheduler.
Hub models load at the recorded snapshot commit. A local model retains its
path and a fingerprint of the selected component files, including their bytes.

If rendering or encoding is interrupted, use the printed fit receipt to
render the same grid from the saved adapter.

```sh
python -m conceptmod.textsliders.train_lora_ltx25 \
  --replay_samples "models/your-slider/checkpoints/<sha256>/fit.json"
```

Replay verifies each completed clip and renders the missing cases. A complete
grid can be republished directly from saved media. `--save_dir` selects another
output directory. The fit receipt marks saved weights, and
`samples/final_meta.json` marks an encoded grid for those weights. Effect and
audiovisual quality require a separate evaluation.

The [original source publication](https://github.com/HyperGAN/ltx25-particle-sliders/blob/ffc51b2df3c0644c6cd763fda8cb43f55c59436b/README.md) records the extracted UNI
implementation, its license and its original CPU and packaging checks.
