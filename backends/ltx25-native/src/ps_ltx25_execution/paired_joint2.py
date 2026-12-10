"""Paired-form joint2 training on the native B,C,T,H,W video velocity of the joint LTX DiT.

Fresh paired training uses the shared-core joint2 winner (particle-joint2-r16-v1).
The cycle28 backend in paired.py stays byte-identical: archived RAWs and FULLs
bind the source of that file, so they keep loading through it unchanged.
"""
from dataclasses import replace

import torch
from particle_sliders import joint2 as recipe
from particle_sliders.joint2_attachment import (
    NativeConstruction, PairedFieldRows, SharedNetAttentionAdapter, open_native_training, paired_native_game,
)
from particle_sliders.backends import FrozenResponseAdapter
from particle_sliders.field_critic import seed_initialization_rng
from particle_sliders.inference import InferenceBackend, InferenceBinding, native_identity
from particle_sliders.lifecycle import Binding, native_cleanup
from particle_sliders.response import ResponseBackend
from particle_sliders.restoration import _restore_all
from ps_ltx25_native import contracts, lifecycle
from ps_ltx25_native.cache import CachedResponses
from ps_ltx25_native.native import NativeVideoResponse
from ps_ltx25_native.render import observation, render_video
from .checkpointing import OfficialLTXCheckpointing, require, source_record
from .paired import PROTOCOL, checkpoint_with_scale, video_projections

NAME = "ltx25_native_video_paired_joint2"
SOURCE = "ltx25-native-video-dit-attn1-attn2-qkvo-joint2-v1"


def verify_runtime():
    from importlib.metadata import version
    if version("particlegan") != recipe.PG_VERSION:
        raise ValueError(f"The paired joint2 video profile requires ParticleGAN {recipe.PG_VERSION}")


def validate_options(options):
    contracts.validate_options({k: v for k, v in options.items() if k != "training_formulation"})
    if options.get("training_formulation", recipe.PROFILE) != recipe.PROFILE:
        raise ValueError("Unsupported LTX paired training formulation")
    for key, expected in (("critic_width", recipe.CRITIC_WIDTH), ("sigma", recipe.SIGMA),
                          ("response_scale", recipe.RESPONSE_SCALE)):
        if options.get(key, expected) != expected:
            raise ValueError(f"The paired LTX profile requires {key}={expected}")


def adapter_for(runtime):
    adapter = SharedNetAttentionAdapter(runtime.transformer, video_projections(runtime.transformer))
    try:
        return adapter.to(runtime.dit_device)
    except BaseException:
        adapter.close()
        raise


def critic_for(channels):
    """The video velocity carries no memory channel, so joint2 uses its plain comparator."""
    return recipe.JointComparatorCritic(channels, channel_axis=1)


class PairedVideoResponse(NativeVideoResponse):
    family = SOURCE

    def generated(self, prepared):
        # Native AV transport returns predictions to the text device. Keep the
        # differentiable video loss on the same device as the DiT adapters.
        return super().generated(prepared).to(self.network.particles.device)

    def metadata(self):
        return dict(FrozenResponseAdapter.metadata(self), protocol=PROTOCOL, source_profile=SOURCE,
                    response_geometry=list(self.shape), architecture=recipe.geometry(),
                    target_names=list(self.network.target_names),
                    fresh_initialization=getattr(self, "fresh_initialization", None))


def capabilities(options):
    return replace(lifecycle.capabilities(options), generator_arm="routed_particle_gan",
                   pg_version=recipe.PG_VERSION, pg_source_profile=recipe.PG_SOURCE_PROFILE,
                   qualification="Paired-form native full 5D video velocity")


def preflight(options, request, staged):
    construction = staged.get("construction")
    if (request["native"] or set(staged) - {"runtime", "construction"}
            or not isinstance(construction, NativeConstruction) or construction.config["options"] != options):
        raise ValueError("Paired video training requires the frozen configuration and fresh/resume intent")
    runtime = staged.get("runtime")
    if runtime is not None and (str(runtime.device) != options.get("text_device", "cpu")
            or str(runtime.dit_device) != options.get("dit_device", "cpu")
            or runtime.dtype != getattr(torch, options.get("base_precision", "bfloat16"))):
        raise ValueError("Borrowed LTX runtime placement or precision differs")


def prepare(options, *, runtime=None, construction):
    verify_runtime()
    owns = runtime is None
    runtime = lifecycle.runtime_from(options) if owns else runtime
    restores = [native_cleanup(module) for module in (runtime.transformer, runtime.text_encoder, runtime.connectors)]
    adapter = None

    def close():
        _restore_all([*([] if adapter is None else [adapter.close]), *reversed(restores),
                      *([runtime.close] if owns else [])])
        restores.clear()

    try:
        shape = contracts.response_shape(options)
        native_rows = CachedResponses(options["cache_dir"], runtime, options["cache_index_sha256"], contracts.geometry(options))
        rows = PairedFieldRows(native_rows, channel_axis=1)
        devices = sorted({dev.index for dev in (runtime.device, runtime.dit_device) if dev.type == "cuda"})
        with torch.random.fork_rng(devices=devices):
            seed_initialization_rng(options.get("seed", 7), devices)
            adapter = adapter_for(runtime)
            critic = critic_for(shape[1]).to(runtime.dit_device)
            backend = PairedVideoResponse(runtime, adapter, shape)
            game = paired_native_game(backend, adapter, rows, critic, construction, response_domain="continuous_field")
        configuration = dict(geometry=contracts.geometry(options), source_profile=SOURCE, architecture=recipe.geometry(),
                             targets=list(adapter.names), initialization=backend.fresh_initialization,
                             weight_policy=contracts.WEIGHT_POLICY)
        spec = NATIVE_BACKEND.specification(backend, model_identity=runtime.identity, protocol=PROTOCOL,
                                            configuration=configuration)
        return Binding(game, close, inference=spec, before_update=lambda _: bool(native_rows.identity()),
                       observation=lambda: observation(runtime))
    except BaseException as error:
        _restore_all([close], primary=error)
        raise


def validate_inference(options, spec):
    from pathlib import Path
    if (set(options) - {"model_dir", "model_lock_sha256", "text_device", "dit_device", "base_precision"}
            or not isinstance(options.get("model_dir"), str) or not Path(options["model_dir"]).is_dir()
            or options.get("base_precision", "bfloat16") not in ("bfloat16", "float32")
            or any(options.get(k, "cpu") not in ("cpu", "cuda:0", "cuda:1") for k in ("dit_device", "text_device"))):
        raise ValueError("Paired LTX replay requires the bound native model and placement")
    c = spec.configuration
    if (set(c) != {"geometry", "source_profile", "architecture", "targets", "initialization", "weight_policy"}
            or spec.identity["protocol"] != PROTOCOL or c["architecture"] != recipe.geometry()
            or c["source_profile"] != SOURCE or c["weight_policy"] != contracts.WEIGHT_POLICY
            or contracts.geometry(c["geometry"]) != c["geometry"] or c["initialization"].get("formulation") != recipe.PROFILE):
        raise ValueError("Paired LTX RAW formulation or model geometry differs")


def prepare_inference(options, spec):
    verify_runtime()
    validate_inference(options, spec)
    runtime = lifecycle.runtime_from(options)
    adapter = None

    def close():
        _restore_all([*([] if adapter is None else [adapter.close]), runtime.close])

    try:
        with torch.random.fork_rng(devices=[]):
            adapter = adapter_for(runtime)
        if list(adapter.names) != spec.configuration["targets"]:
            raise ValueError("Paired RAW video attention placement differs from this DiT")
        g = spec.configuration["geometry"]
        backend = PairedVideoResponse(runtime, adapter, contracts.response_shape(g))
        backend.fresh_initialization = spec.configuration["initialization"]
        identity = native_identity(backend, model_identity=runtime.identity, protocol=PROTOCOL)

        def response(*, strength, seed, condition, latent, timestep):
            with adapter.scaled(strength):
                return backend._velocity(condition, latent, torch.as_tensor(timestep)).detach().clone()

        def render(*, strength, seed, prompt, images=None, output_type="pil"):
            if images is not None:
                raise ValueError("This native LTX sampler accepts a text prompt")
            return render_video(runtime, adapter, g, prompt=prompt, strength=strength, seed=seed, output_type=output_type)
        return InferenceBinding(adapter, identity, close, response=response, render=render, observation=lambda: observation(runtime))
    except BaseException as error:
        _restore_all([close], primary=error)
        raise


NATIVE_BACKEND = InferenceBackend(NAME, replace(lifecycle.INFERENCE_CAPABILITIES, generator_arm="routed_particle_gan"),
                                  prepare_inference, validate_inference, preflight=lifecycle.preflight_inference)
BACKEND = ResponseBackend(NAME, capabilities({}), prepare, validate_options, configure_capabilities=capabilities,
                          preflight=preflight)


def open_training(config, *, resume=None, **staged):
    return open_native_training(BACKEND, config, resume=resume, **staged)


class PairedCheckpointing(OfficialLTXCheckpointing):
    @staticmethod
    def route(session, transformer):
        network = session.game.network
        require(isinstance(session.game.backend, PairedVideoResponse)
                and isinstance(network, SharedNetAttentionAdapter)
                and network.names == tuple(site.name for site in video_projections(transformer)),
                "Expected the complete paired video DiT attention placement")
        return ({"adapter": source_record(type(network)), "backend": source_record(type(session.game.backend))},
                "Video DiT attention adapters with per-forward slider strength restored during recomputation")

    def enable(self):
        def checkpoint_block(module, *args):
            return checkpoint_with_scale(self.session.game.network, module, *args)
        self.transformer.enable_gradient_checkpointing(gradient_checkpointing_func=checkpoint_block)


def install_paired_union(network, packets, weights):
    """Weight entire independently routed residuals before one native add/cast per projection.

    Every joint2 leaf routes its branches through its OWN shared mixing net,
    which the adapter saves once under "net."; each leaf's branches get that net.
    """
    from contextlib import ExitStack
    from copy import deepcopy
    import math

    if len(packets) != len(weights) or len(weights) < 2 or not all(map(math.isfinite, weights)):
        raise ValueError("Two or more independent finite-weight paired RAW sources are required")
    banks = [p["network"]["particles"].to(network.particles).detach() for p in packets[1:]]
    nets = []
    for packet in packets[1:]:
        net = deepcopy(network.net).eval().requires_grad_(False)
        net.load_state_dict({k.removeprefix("net."): v for k, v in packet["network"].items()
                             if k.startswith("net.")}, strict=True)
        nets.append(net)
    with ExitStack() as rollback:
        for i, branch in enumerate(network.branches):
            prefix = f"branches.{i}."
            extras = []
            for packet, bank, net, weight in zip(packets[1:], banks, nets, weights[1:], strict=True):
                module = deepcopy(branch, {id(network.net): net}).eval().requires_grad_(False)
                module.load_state_dict({k.removeprefix(prefix):v for k,v in packet["network"].items()
                                        if k.startswith(prefix)}, strict=True)
                extras.append((module, bank, weight))

            def combined(x, particles, original=branch.forward, extras=extras):
                value = original(x, particles) * weights[0]
                for module, bank, weight in extras:
                    value = value + module(x, bank) * weight
                return value

            if "forward" in vars(branch):
                rollback.callback(setattr, branch, "forward", branch.forward)
            else:
                rollback.callback(delattr, branch, "forward")
            branch.forward = combined
        return rollback.pop_all().close
