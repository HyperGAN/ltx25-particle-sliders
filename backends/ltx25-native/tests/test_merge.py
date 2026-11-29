"""Exercise the exported union on independent LTX host projections and the RAW reader."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ps_ltx25_execution.merge import MODEL, PROFILES, _cohort, install
from ps_ltx25_native.adapter import Branch
from ps_ltx25_native.contracts import MODEL_ID, MODEL_REVISION


def test_signed_factors_keep_each_native_delta_and_restore_the_first_adapter():
    with torch.random.fork_rng():
        torch.manual_seed(610)
        branch = Branch(nn.Linear(7, 5, bias=False))
        host = nn.Module()
        host.branches = nn.ModuleList([branch])
        session = SimpleNamespace(binding=SimpleNamespace(network=host))
        packets = [{"network": {"branches.0.down.weight": torch.randn(4, 7),
                                "branches.0.up.weight": torch.randn(5, 4)}} for _ in range(2)]
        host.load_state_dict(packets[0]["network"])
        x = torch.randn(64, 7)
        base = branch(x).detach().clone()
        original = branch.down.weight, branch.up.weight
        weights = [1.25, -.65]
        expected = sum(w * (x @ p["network"]["branches.0.down.weight"].T
                            @ p["network"]["branches.0.up.weight"].T)
                       for p, w in zip(packets, weights))
        restore = install(session, packets, weights)
        try:
            assert branch.down.out_features == branch.up.in_features == 8
            torch.testing.assert_close(branch(x), expected)
        finally:
            restore()
        assert branch.down.weight is original[0] and branch.up.weight is original[1]
        torch.testing.assert_close(branch(x), base, atol=0, rtol=0)


def test_cohort_binds_original_backend_base_and_geometry_across_training_seeds():
    name = "ltx25_native_video"
    protocol, profile = PROFILES[name]
    spec = {"backend": name, "configuration": {"source_profile": profile, "rank": 4, "alpha": 4.,
            "geometry": {"frames": 17}, "initialization": {"cohort_id": "seed-19"}},
            "identity": {"protocol": protocol, "network_schema": {
                "branches.0.down.weight": [[4, 7], "torch.float32"],
                "branches.0.up.weight": [[5, 4], "torch.float32"]}, "model": {"model_id": MODEL_ID, "revision": MODEL_REVISION}}}
    cohort = _cohort(spec)
    spec["configuration"]["initialization"]["cohort_id"] = "seed-27"
    assert _cohort(spec) == cohort
    spec["configuration"]["geometry"]["frames"] = 25
    assert _cohort(spec) != cohort
    spec["backend"] = MODEL
    with pytest.raises(ValueError, match="native rank-4"):
        _cohort(spec)


def test_single_file_response_on_the_native_lifecycle(tmp_path, monkeypatch):
    from particle_sliders.inference import read_inference
    from particle_sliders.lifecycle import SessionConfig
    from ps_ltx25_execution.merge import merge, open_merged
    from ps_ltx25_native import lifecycle
    from ps_ltx25_native.adapter import TextConnectorLoRA
    from ps_ltx25_native.contracts import BACKEND_NAME, response_shape
    from test_native_runtime import TinyLTX, write_cache

    def runtime():
        r = TinyLTX()
        r.identity.update(model_id=MODEL_ID, revision=MODEL_REVISION)
        r.scheduler = None
        r.close = lambda: None
        return r

    # Use the actual product training/export/response callbacks with the CPU
    # fixture's four-layer TE and one video connector.
    cache = tmp_path / "cache"
    cache.mkdir()
    opts = dict(model_dir=str(tmp_path), model_lock_sha256="0" * 64, cache_dir=str(cache),
                height=64, width=64, frames=9, steps=2, critic_width=2, ema_decay=None,
                base_precision="float32")
    opts["cache_index_sha256"] = write_cache(cache, runtime(), opts)
    sources = []
    for seed, weight in ((13, -.65), (27, 1.25)):
        raw = tmp_path / f"source-{seed}.pt"
        config = SessionConfig(BACKEND_NAME, f"merge-fixture-{seed}", **dict(opts, seed=seed))
        with lifecycle.open_training(config, runtime=runtime()) as train:
            train.step()
            train.export_inference(raw)
        sources.append({"path": str(raw), "weight": weight})
    path = tmp_path / "merged.safetensors"
    receipt = merge(dict(model=MODEL, sources=sources, output=str(path), options={}))
    assert receipt["method"] == "exact_native_union"
    monkeypatch.setattr(lifecycle, "runtime_from", lambda _: runtime())

    ref = runtime()
    hooks = []
    try:
        for source in sources:
            hook = TextConnectorLoRA(ref.text_encoder, ref.connectors).attach()
            hook.load_state_dict(read_inference(source["path"])["network"])
            hooks.append(hook)
        native = {"tokens": torch.full((1, 1, 4), .3), "native": {
            "encoder_attention_mask": torch.ones(1, 1, dtype=torch.bool),
            "audio_hidden_states": torch.zeros(1, 1), "audio_encoder_hidden_states": torch.zeros(1, 1),
            "audio_encoder_attention_mask": torch.ones(1, 1, dtype=torch.bool),
            "num_frames": 2, "height": 2, "width": 2, "fps": 24.,
            "audio_num_frames": 1, "video_coords": torch.zeros(1, 1), "audio_coords": torch.zeros(1, 1),
            "isolate_modalities": False, "spatio_temporal_guidance_blocks": None,
            "perturbation_mask": None, "use_cross_timestep": True, "attention_kwargs": None}}
        args = dict(condition=native, latent=torch.zeros(response_shape(opts)), timestep=torch.tensor([.1]))
        with open_merged(path, operation="response", native_request=args,
                         options={k: opts[k] for k in ("model_dir", "model_lock_sha256", "base_precision")}) as merged:
            for strength in (0., .25, 1.):
                for hook, source in zip(hooks, sources):
                    hook.scale = strength * source["weight"]
                expected = args["latent"] + ref.encode(native["tokens"])[0].mean()
                torch.testing.assert_close(merged.response(strength=strength, **args), expected)
    finally:
        for hook in hooks:
            hook.close()
