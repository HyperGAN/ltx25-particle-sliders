"""Native cache, live PG, FULL restore and RAW inference on a small video DiT."""
import torch
from torch import nn
import pytest

from particle_sliders.anima_v2 import PROFILE, geometry as recipe
from particle_sliders.inference import open_inference
from particle_sliders.lifecycle import SessionConfig
from ps_ltx25_execution import paired
from ps_ltx25_execution.api import select_training
from ps_ltx25_native import lifecycle
from ps_ltx25_native.contracts import BACKEND_NAME, MODEL_ID, MODEL_REVISION
from test_native_runtime import TinyLTX, write_cache


class VideoDiT(nn.Module):
    def __init__(self):
        super().__init__()
        block = nn.Module()
        for name in ("attn1", "attn2", "audio_attn1", "audio_to_video_attn"):
            attn = nn.Module()
            for key in ("to_q", "to_k", "to_v"):
                setattr(attn, key, nn.Linear(4, 4, bias=False))
            attn.to_out = nn.Sequential(nn.Linear(4, 4, bias=False))
            setattr(block, name, attn)
        self.transformer_blocks = nn.ModuleList([block])
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.eye_(layer.weight)
        self.requires_grad_(False).eval()

    def forward(self, x):
        for block in self.transformer_blocks:
            for attn in (block.attn1, block.attn2):
                x = attn.to_out((attn.to_q(x) + attn.to_k(x) + attn.to_v(x)) / 3)
        return x


class VideoRuntime(TinyLTX):
    def __init__(self):
        super().__init__()
        self.transformer = VideoDiT()
        self.scheduler = object()
        self.identity.update(model_id=MODEL_ID, revision=MODEL_REVISION)

    def call(self, *, hidden_states, encoder_hidden_states, **_native):
        return (hidden_states + self.transformer(encoder_hidden_states).mean(),)

    def close(self):
        self.transformer = self.connectors = self.text_encoder = None


def test_paired_train_resume_and_replay(tmp_path, monkeypatch):
    runtime = VideoRuntime()
    cache = tmp_path / "cache"
    cache.mkdir()
    options = dict(model_dir=str(tmp_path), model_lock_sha256="0"*64, cache_dir=str(cache),
                   height=64, width=64, frames=9, steps=3, ema_decay=None, base_precision="float32")
    options["cache_index_sha256"] = write_cache(cache, runtime, options)
    config = select_training(SessionConfig(BACKEND_NAME, "paired-test", **options), None)
    assert config.backend == paired.NAME and config.options["training_formulation"] == PROFILE
    with paired.open_training(config, runtime=runtime) as run:
        game = run.game
        assert game.signature["formulation"] == recipe() and game.critic.channels == 128
        assert len(game.network.names) == 8 and not any("audio" in n for n in game.network.names)
        assert game.response_shape == (1,128,2,2,2) and game.sigma == .15
        row = game.rows[0]
        assert torch.allclose(game.backend.generated(row), row.neutral)
        run.step()
        before = run.checkpoint()
        run.export_inference(tmp_path / "raw1.pt")
        metrics = run.step()
        expected = game.backend.generated(row)
        raw = run.export_inference(tmp_path / "raw2.pt", selection="raw")
        assert not torch.equal(expected, row.neutral)

    assert select_training(config, before) == config
    with paired.open_training(config, runtime=VideoRuntime(), resume=before) as resumed:
        assert resumed.step() == metrics
        assert resumed.export_inference(selection="raw")["sha256"] == raw["sha256"]
    monkeypatch.setattr(lifecycle, "runtime_from", lambda _: VideoRuntime())
    local = {k:options[k] for k in ("model_dir", "model_lock_sha256", "base_precision")}
    request = dict(condition=row.row.neutral, latent=row.row.latent, timestep=row.row.timestep)
    with open_inference(raw, backend=paired.NATIVE_BACKEND, options=local, operation="response",
                        native_request=request) as session:
        actual = session.response(strength=1., seed=7, **request)
        assert torch.equal(expected, actual)

    from ps_ltx25_execution.merge import merge, open_merged
    merged = tmp_path / "union.safetensors"
    sources = [dict(path=str(tmp_path / "raw1.pt"), weight=.7), dict(path=str(tmp_path / "raw2.pt"), weight=-1.)]
    merge(dict(model="ltx-2.5", sources=sources, output=str(merged), options={}))
    with open_merged(merged, operation="response", native_request=request, options=local,
                     required_backend=(BACKEND_NAME, paired.NAME), backend=paired.NATIVE_BACKEND) as union:
        assert torch.isfinite(union.response(strength=.5, seed=7, **request)).all()


def test_checkpointed_video_adapters_bind_forward_strength_until_backward():
    model = VideoDiT()
    runtime = VideoRuntime()
    runtime.transformer = model
    adapter = paired.adapter_for(runtime)
    with torch.no_grad():
        for branch in adapter.branches:
            nn.init.normal_(branch.up.weight)
    x = torch.randn(1, 2, 4)
    owned = tuple(adapter.parameters())
    with adapter.scaled(-.5):
        direct = torch.autograd.grad(model(x).sum(), owned)
        result = paired.checkpoint_with_scale(adapter, model, x)
    assert adapter.scale == 1.
    replay = torch.autograd.grad(result.sum(), owned)
    for actual, expected in zip(replay, direct, strict=True):
        torch.testing.assert_close(actual, expected)
    adapter.close()


def test_archived_full_uses_its_sealed_backend():
    old = SessionConfig(BACKEND_NAME, "historical")
    packet = {"manifest": {"config":old.as_dict()}}
    assert select_training(old, packet) == old
    assert select_training(SessionConfig(BACKEND_NAME,"historical",training_formulation="legacy"), None) == old
    with pytest.raises(ValueError, match="differs"):
        select_training(SessionConfig(BACKEND_NAME,"historical",training_formulation=PROFILE), packet)


def test_merged_cycle28_leaves_keep_independent_banks_and_signed_scale():
    from types import SimpleNamespace
    from ps_ltx25_execution.merge import install

    runtime = VideoRuntime()
    first, second = paired.adapter_for(runtime), paired.adapter_for(runtime)
    second.close()
    with torch.no_grad():
        for network in (first, second):
            for branch in network.branches:
                torch.nn.init.normal_(branch.up.weight)
    x = torch.rand(2, 4)
    first_branch, second_branch = first.branches[0], second.branches[0]
    expected = -.4 * first_branch(x, first.particles) + .8 * second_branch(x, second.particles)
    baseline = first_branch(x, first.particles)
    session = SimpleNamespace(binding=SimpleNamespace(network=first))
    reset = install(session, [{"network": net.state_dict()} for net in (first, second)], [-.4,.8])
    try:
        torch.testing.assert_close(first_branch(x, first.particles), expected)
    finally:
        reset()
        first.close()
    torch.testing.assert_close(first_branch(x, first.particles), baseline)
