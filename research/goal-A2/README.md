# A2 audiovisual research

The development and held-out TSVs predeclare six prompts per concept on each split. Seeds in the TSVs are render seeds. Train separate adapters at seeds 1, 2 and 3. The training teachers come from the product's smile and chiaroscuro YAML files. Keep held-out media unseen during selection.

The host runner calls `run_arm.main(argv, admission=owner)` for training, fixed-strength latent rendering and decoder phases. Use the backend's documented scheduled renderer inside the appropriate strict RAW owner for timing arms. Training requires a genuine current-cohort session config with its own frozen cache, live admission and authentic leases. A standalone unowned attempt exercises the product's entry guard. It cannot measure hardware fit.

## Offline checks

Run from the product root. Use the installed product for the software checks. The calibration reader additionally needs Python 3.11+, NumPy, Pillow, FFmpeg and FFprobe.

```sh
ltx25-native check
python research/goal-A2/retained.py
PYTHONPATH=research/goal-A2 python -m pytest -q research/goal-A2/score
python research/goal-A2/score/media.py CLIP.mp4 NEW_DIR
python research/goal-A2/score/calibration.py prepare NEW_CAL_DIR RETAINED_LTX_CLIP_DIRECTORY
```

The calibration command resolves six published Warm Sunset MP4s by hash, checks their archived whole-AV statuses, and extracts the registered endpoint frames and stereo waveforms. It makes twelve blinded image pairs and twelve blinded sound comparisons. Keep the answer key separate from judging. These six clips come from two scenes. A successful calibration on them would have limited coverage. A missing reading remains unmeasured.

`score/rubric.json` specifies the judgments. Bind retained normalized readings to the exact inputs and rubric. Calibration accepts a JSON object with `rubric_sha256` and `values` mapping each blind content digest to a 0–1 decision. `calibration.py qualify FOLDER READINGS.json` emits the six separations per modality for `score_pair.py OFF_MEDIA ON_MEDIA CONTROL_MEDIA READINGS CALIBRATION`. Per-clip readings use the fields exercised in `score/test_score.py`. Raw service responses and their request/media bindings must accompany any claimed readings. A transcript on a speech case comes from the locally frozen Whisper model. The two audio files carry the same spoken words only if the normalized nonempty transcripts match. Stereo level differences use channel-wise RMS dBFS on the complete stream.

For one completed seed supply `parse_run.parse(product_root, out)` with the actual training directory under `out/training` and an `out/cases.json` referring to one frozen concept and panel. Include file records (absolute path, bytes and SHA-256) for `config`, `calibration` and each case's `off`, `on`, `off_control` decoder receipts and `readings`. All six cases must match the registered prompts and render seeds. Receipts preserve the native phase, RAW and file hashes. Base versus zero strength and monotonicity require their own matched replay panels.
