# LTX 2.5 particle sliders

**Memory (calculated):** native BF16 batch2 default video training: **2 GPUs, plan48/80 GiB VRAM /56 GiB RAM**; sampling: **48/48 GiB**. Larger videos have no fixed maximum. See [MEMORY.md](MEMORY.md) for the complete budgets and assumptions.

The [isolated CPU preview](backends/ltx25-modern/README.md) uses Particle Sliders
core 0.16.0 and ParticleGAN 0.16.0. It exercises synthetic video-field training,
exact FULL resume and RAW response inference with a framewise Conv2d critic.

The [native LTX 2.5 owner package](backends/ltx25-native/README.md) also uses
core 0.16.0 and ParticleGAN 0.16.0. It preserves the full native video and
context critic and uses the stock Unified v17 optimizer, loss, and penalty.
Use the [original checkout](https://github.com/HyperGAN/ltx25-particle-sliders/tree/ffc51b2df3c0644c6cd763fda8cb43f55c59436b)
for earlier FULL and RAW artifacts and their measured rates.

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
