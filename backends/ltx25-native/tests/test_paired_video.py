"""Native cache, PG penalty, archive restoration and inference on a small video DiT."""
import torch
from torch import nn
import pytest

import hashlib
from pathlib import Path

from particle_sliders import anima_v2 as cycle28
from particle_sliders.anima_v2 import PairedFormCritic
from particle_sliders.joint2 import PROFILE, JointComparatorCritic, geometry as recipe, pair_condition
from particle_sliders.joint2_attachment import PairedFieldRows, SharedNetAttentionAdapter
from particle_sliders.backends import PreparedResponse
from particle_sliders.inference import open_inference
from particle_sliders.lifecycle import SessionConfig
from ps_ltx25_execution import paired, paired_joint2, video_field, video_field_joint2
from ps_ltx25_execution.api import GEOMETRY, select_training
from ps_ltx25_native import lifecycle
from ps_ltx25_native.contracts import BACKEND_NAME, MODEL_ID, MODEL_REVISION
from test_native_runtime import TinyLTX, write_cache

# Fresh runs train joint2; archived cycle28 FULLs and RAWs keep their own backend.
FORMULATIONS = [pytest.param(PROFILE, paired_joint2, id="joint2"),
                pytest.param(cycle28.PROFILE, paired, id="cycle28")]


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
                   steps=3, ema_decay=None, base_precision="float32", **GEOMETRY)
    options["cache_index_sha256"] = write_cache(cache, runtime, options)
    config = select_training(SessionConfig(BACKEND_NAME, "paired-test", **options), None)
    assert config.backend == video_field_joint2.NAME and config.options["training_formulation"] == PROFILE
    with video_field_joint2.open_training(config, runtime=runtime) as run:
        game = run.game
        assert game.signature["formulation"] == recipe() and game.critic.channels == 128
        assert isinstance(game.critic, JointComparatorCritic) and isinstance(game.network, SharedNetAttentionAdapter)
        assert len({id(branch.net) for branch in game.network.branches}) == 1
        assert game.signature["backend"]["source_profile"] == paired_joint2.SOURCE
        assert game.signature["pg_version"] == "0.18.1"
        assert len(game.network.names) == 8 and not any("audio" in n for n in game.network.names)
        # The owner's 147,456 scalars exercise ParticleGAN's >8,192-coordinate penalty.
        assert game.response_shape == (1, 128, 48, 24) and game.sigma == .15
        assert game.signature["backend"]["response_geometry"] == [1, 128, 3, 16, 24]
        row = game.rows[0]
        assert torch.allclose(game.backend.generated(row), row.neutral)
        run.step()
        before = run.checkpoint()
        run.export_inference(tmp_path / "raw1.pt")
        metrics = run.step()
        expected = run.evaluate(0)
        assert torch.equal(expected.flatten(2, 3), game.backend.generated(row))
        raw = run.export_inference(tmp_path / "raw2.pt", selection="raw")
        assert not torch.equal(expected.flatten(2, 3), row.neutral)

    assert select_training(config, before) == config
    with video_field_joint2.open_training(config, runtime=VideoRuntime(), resume=before) as resumed:
        assert resumed.step() == metrics
        assert resumed.export_inference(selection="raw")["sha256"] == raw["sha256"]
    monkeypatch.setattr(lifecycle, "runtime_from", lambda _: VideoRuntime())
    local = {k:options[k] for k in ("model_dir", "model_lock_sha256", "base_precision")}
    request = dict(condition=row.row.neutral, latent=row.row.latent, timestep=row.row.timestep)
    with open_inference(raw, options=local, operation="response",
                        native_request=request) as session:
        actual = session.response(strength=1., seed=7, **request)
        assert torch.equal(expected, actual)

    from ps_ltx25_execution.merge import merge, open_merged
    merged = tmp_path / "union.safetensors"
    sources = [dict(path=str(tmp_path / "raw1.pt"), weight=.7), dict(path=str(tmp_path / "raw2.pt"), weight=-1.)]
    merge(dict(model="ltx-2.5", sources=sources, output=str(merged), options={}))
    with open_merged(merged, operation="response", native_request=request, options=local,
                     required_backend=(BACKEND_NAME, video_field_joint2.NAME)) as union:
        assert torch.isfinite(union.response(strength=.5, seed=7, **request)).all()


def test_field_keeps_video_coordinates_paired_and_differentiable():
    torch.manual_seed(20)
    native = torch.randn(1, 4, 2, 3, 5)
    neutral = native.roll(1, dims=2)
    row = PreparedResponse(row=None, target=native, neutral=neutral)

    class Rows:
        response_shape = native.shape

        def __getitem__(self, index):
            return row

        def identity(self):
            return {"name": "coordinate-test"}

    rows = PairedFieldRows(video_field.VideoRows(Rows()), channel_axis=1)
    field = rows[0]
    for t in range(2):
        for h in range(3):
            assert torch.equal(field.target[:, :, t * 3 + h], native[:, :, t, h])
            assert torch.equal(field.neutral[:, :, t * 3 + h], neutral[:, :, t, h])
    cond = rows.conditions([0])
    assert torch.equal(cond, pair_condition(native, neutral))
    for critic in (JointComparatorCritic(4).eval(), PairedFormCritic(4).eval()):
        sample = torch.randn_like(native).requires_grad_()
        original = critic(sample, cond)
        folded = critic(sample.flatten(2, 3), cond)
        torch.testing.assert_close(original, folded)
        torch.testing.assert_close(torch.autograd.grad(original.sum(), sample)[0],
                                   torch.autograd.grad(folded.sum(), sample)[0])


@pytest.mark.parametrize("formulation, module", [pytest.param(PROFILE, video_field_joint2, id="joint2"),
                                                 pytest.param(cycle28.PROFILE, paired, id="cycle28")])
def test_original_paired_full_and_raw_replay_through_sealed_factory(tmp_path, monkeypatch, formulation, module):
    cache = tmp_path / "cache"
    cache.mkdir()
    runtime = VideoRuntime()
    options = dict(model_dir=str(tmp_path), model_lock_sha256="0" * 64, cache_dir=str(cache),
                   height=64, width=64, frames=9, steps=3, ema_decay=None, base_precision="float32")
    options["cache_index_sha256"] = write_cache(cache, runtime, options)
    config = SessionConfig(module.NAME, "original-paired", training_formulation=formulation, **options)
    with module.open_training(config, runtime=runtime) as original:
        assert original.game.signature["formulation"]["formulation"] == formulation
        original.step()
        expected = original.evaluate(0)
        row = original.game.rows[0].row
        full, raw = original.checkpoint(), original.export_inference(selection="raw")
    requested = SessionConfig(BACKEND_NAME, "original-paired", **options)
    assert select_training(requested, full) == config
    with module.open_training(config, runtime=VideoRuntime(), resume=full) as restored:
        assert restored.checkpoint()["sha256"] == full["sha256"]
        assert torch.equal(restored.evaluate(0), expected)
    monkeypatch.setattr(lifecycle, "runtime_from", lambda _: VideoRuntime())
    local = {k: options[k] for k in ("model_dir", "model_lock_sha256", "base_precision")}
    request = dict(condition=row.neutral, latent=row.latent, timestep=row.timestep)
    with open_inference(raw, options=local, operation="response", native_request=request) as archived:
        assert torch.equal(archived.response(strength=1., seed=7, **request), expected)


@pytest.mark.parametrize("formulation, module", FORMULATIONS)
def test_checkpointed_video_adapters_bind_forward_strength_until_backward(formulation, module):
    model = VideoDiT()
    runtime = VideoRuntime()
    runtime.transformer = model
    adapter = module.adapter_for(runtime)
    with torch.no_grad():
        for branch in adapter.branches:
            nn.init.normal_(branch.up.weight)
    x = torch.randn(1, 2, 4)
    owned = tuple(adapter.parameters())
    with adapter.scaled(-.5):
        direct = torch.autograd.grad(model(x).sum(), owned)
        result = module.checkpoint_with_scale(adapter, model, x)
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
    for formulation in (PROFILE, cycle28.PROFILE):
        with pytest.raises(ValueError, match="differs"):
            select_training(SessionConfig(BACKEND_NAME,"historical",training_formulation=formulation), packet)


def test_fresh_requests_train_joint2_and_archived_paired_fulls_keep_cycle28():
    fresh = select_training(SessionConfig(BACKEND_NAME, "fresh"), None)
    assert fresh.backend == video_field_joint2.NAME and fresh.options["training_formulation"] == PROFILE
    assert fresh.options["export_policy"] == "paired-up-v2"
    legacy = SessionConfig(video_field_joint2.NAME, "older", training_formulation=PROFILE)
    saved = {"manifest": {"config": legacy.as_dict()}}
    assert select_training(SessionConfig(BACKEND_NAME, "older"), saved) == legacy
    with pytest.raises(ValueError, match="delivery policy"):
        select_training(SessionConfig(BACKEND_NAME, "older", export_policy="paired-up-v2"), saved)
    for name in (video_field.NAME, paired.NAME):
        archived = SessionConfig(name, "archived", training_formulation=cycle28.PROFILE)
        packet = {"manifest": {"config": archived.as_dict()}}
        assert select_training(SessionConfig(BACKEND_NAME, "archived"), packet) == archived
        with pytest.raises(ValueError, match="differs"):
            select_training(SessionConfig(BACKEND_NAME, "archived", training_formulation=PROFILE), packet)
    explicit = select_training(SessionConfig(BACKEND_NAME, "c28", training_formulation=cycle28.PROFILE), None)
    assert explicit.backend == video_field.NAME and explicit.options["training_formulation"] == cycle28.PROFILE


def test_owner_delivery_uses_calibrated_video_and_preserves_full(tmp_path):
    from types import SimpleNamespace
    from particle_sliders.export_v2 import EXPORT_V2, export_weights, verify_receipt
    from particle_sliders.inference import read_inference
    from ps_ltx25_execution.api import OwnedTraining
    from ps_ltx25_execution.checkpointing import OfficialLTXCheckpointing, _MISSING, _fields, _parameter_identity

    class FixtureCheckpointing(OfficialLTXCheckpointing):
        """Use the small CPU video DiT with the native checkpoint scale function."""
        def __init__(self, session, transformer):
            self.session, self.transformer = session, transformer
            self._next, self._active, self._failed = session.game.completed_steps + 1, False, False
            self._manifest, self._signature = session.manifest, session.game.signature
            self._modules = tuple(transformer.named_modules())
            self._original = tuple((name, module, _fields(module)) for name, module in self._modules)
            self._parameters = _parameter_identity(transformer)
            self._methods = {"forward": _MISSING}

        def enable(self):
            native = self.transformer.forward
            self.transformer.forward = lambda x: paired_joint2.checkpoint_with_scale(self.session.game.network, native, x)

    runtime = VideoRuntime()
    cache = tmp_path / "cache"
    cache.mkdir()
    options = dict(model_dir=str(tmp_path), model_lock_sha256="0"*64, cache_dir=str(cache),
                   steps=2, ema_decay=None, base_precision="float32", height=64, width=64, frames=9)
    options["cache_index_sha256"] = write_cache(cache, runtime, options)
    requested = SessionConfig(BACKEND_NAME, "delivery", **options)
    config = select_training(requested, None)
    storage = SimpleNamespace(assert_inactive=lambda: None, placement=SimpleNamespace(assert_resting=lambda: None))
    with video_field_joint2.open_training(config, runtime=runtime) as run:
        run.step()
        full = run.checkpoint()
        checkpoint = FixtureCheckpointing(run, runtime.transformer)
        owner = OwnedTraining(run, checkpoint, storage, lambda: None, {})
        commit = owner.commit(tmp_path)
        assert commit["export_policy"] == EXPORT_V2 and commit["selection"] == "raw"
        proof = verify_receipt(commit["RAW"]["path"])
        assert proof["completed_steps"] == 1 and proof["full_sha256"] == commit["FULL"]["sha256"]
        assert full["sha256"] == run.checkpoint()["sha256"]
        assert "forward" not in vars(runtime.transformer)
        with export_weights(run.game, groups=[0, 1]):
            expected = run.export_inference()
        assert read_inference(commit["RAW"]["path"])["sha256"] == expected["sha256"]
        second = run.step()
    assert select_training(requested, full) == config
    with video_field_joint2.open_training(config, runtime=VideoRuntime(), resume=full) as resumed:
        assert second == resumed.step()


def test_archived_cycle28_factories_stay_byte_identical():
    # Archived RAWs and FULLs bind the sha256 of these files; any edit orphans them.
    root = Path(paired.__file__).parent
    assert {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("paired.py", "video_field.py")} == {
        "paired.py": "514fe1604fd156b891c36125c1194914a37f2f9406f233bc1ff949d85047bfa4",
        "video_field.py": "814635ef095ecfbfe6226c7b50afcdf29191f9dba6be044f2e2b628fada9b6e5"}


@pytest.mark.parametrize("formulation, module", FORMULATIONS)
def test_merged_paired_leaves_keep_independent_banks_and_signed_scale(formulation, module):
    from types import SimpleNamespace
    from ps_ltx25_execution.merge import install

    runtime = VideoRuntime()
    first, second = module.adapter_for(runtime), module.adapter_for(runtime)
    if formulation == PROFILE:
        # Each joint2 leaf brings its own shared mixing net as well as its own bank.
        with torch.no_grad():
            for parameter in second.net.parameters():
                parameter.add_(torch.randn_like(parameter))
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
