"""Present the native LTX video to the joint2 4D image penalty as (B,C,T*H,W).

The cycle28 counterpart in video_field.py stays byte-identical for archived
RAWs and FULLs, which bind the source of that file.
"""
from dataclasses import replace

import torch
from particle_sliders import joint2 as recipe
from particle_sliders.joint2_attachment import PairedFieldRows, open_native_training, paired_native_game
from particle_sliders.field_critic import seed_initialization_rng
from particle_sliders.inference import InferenceBackend, InferenceBinding, native_identity
from particle_sliders.lifecycle import Binding, native_cleanup
from particle_sliders.response import ResponseBackend
from particle_sliders.restoration import _restore_all
from ps_ltx25_native import contracts, lifecycle
from ps_ltx25_native.cache import CachedResponses
from ps_ltx25_native.render import observation, render_video

from . import paired_joint2 as paired
from .video_field import LAYOUT, VideoRows, field_shape

NAME = "ltx25_native_video_paired_field_joint2"
validate_options = paired.validate_options


class VideoFieldResponse(paired.PairedVideoResponse):
    def native_generated(self, prepared):
        return super().generated(prepared)

    def generated(self, prepared):
        # The model still runs the original joint audiovisual call on the native
        # latent. Only its full video result enters the critic in the image view.
        native = replace(prepared, target=prepared.target.reshape(self.shape),
                         neutral=prepared.neutral.reshape(self.shape))
        return super().generated(native).flatten(2, 3)

    def metadata(self):
        return dict(super().metadata(), pg_layout=LAYOUT, pg_response_shape=list(field_shape(self.shape)))


def capabilities(options):
    return replace(paired.capabilities(options), response_shape=field_shape(contracts.response_shape(options)),
                   response_kind="native-video-velocity-time-height-folded")


def prepare(options, *, runtime=None, construction):
    paired.verify_runtime()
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
        native_rows = CachedResponses(options["cache_dir"], runtime, options["cache_index_sha256"],
                                      contracts.geometry(options))
        rows = PairedFieldRows(VideoRows(native_rows), channel_axis=1)
        devices = sorted({dev.index for dev in (runtime.device, runtime.dit_device) if dev.type == "cuda"})
        with torch.random.fork_rng(devices=devices):
            seed_initialization_rng(options.get("seed", 7), devices)
            adapter = paired.adapter_for(runtime)
            critic = paired.critic_for(shape[1]).to(runtime.dit_device)
            backend = VideoFieldResponse(runtime, adapter, shape)
            game = paired_native_game(backend, adapter, rows, critic, construction, response_domain="continuous_field")

        # RAW responses and public evaluation retain the full native shape.
        configuration = dict(geometry=contracts.geometry(options), source_profile=paired.SOURCE,
                             architecture=recipe.geometry(), targets=list(adapter.names),
                             initialization=backend.fresh_initialization, weight_policy=contracts.WEIGHT_POLICY)
        spec = NATIVE_BACKEND.specification(backend, model_identity=runtime.identity,
                                            protocol=paired.PROTOCOL, configuration=configuration)

        def evaluate(*, index, split, strength, seed):
            if split != "train" or not 0 <= index < len(native_rows):
                raise ValueError("Unknown native LTX evaluation row or split")
            prepared = native_rows[index]
            request = replace(prepared, row=replace(prepared.row, scale=strength))
            return backend.native_generated(request).detach().clone()

        return Binding(game, close, inference=spec, response=evaluate,
                       before_update=lambda _: bool(native_rows.identity()), observation=lambda: observation(runtime))
    except BaseException as error:
        _restore_all([close], primary=error)
        raise


def prepare_inference(options, spec):
    paired.verify_runtime()
    paired.validate_inference(options, spec)
    runtime = lifecycle.runtime_from(options)
    adapter = None

    def close():
        _restore_all([*([] if adapter is None else [adapter.close]), runtime.close])

    try:
        with torch.random.fork_rng(devices=[]):
            adapter = paired.adapter_for(runtime)
        if list(adapter.names) != spec.configuration["targets"]:
            raise ValueError("Paired RAW video attention placement differs from this DiT")
        g = spec.configuration["geometry"]
        backend = VideoFieldResponse(runtime, adapter, contracts.response_shape(g))
        backend.fresh_initialization = spec.configuration["initialization"]
        identity = native_identity(backend, model_identity=runtime.identity, protocol=paired.PROTOCOL)

        def response(*, strength, seed, condition, latent, timestep):
            return backend.velocity(condition, latent, torch.as_tensor(timestep), scale=strength).detach().clone()

        def render(*, strength, seed, prompt, images=None, output_type="pil"):
            if images is not None:
                raise ValueError("This native LTX sampler accepts a text prompt")
            return render_video(runtime, adapter, g, prompt=prompt, strength=strength, seed=seed, output_type=output_type)
        return InferenceBinding(adapter, identity, close, response=response, render=render,
                                observation=lambda: observation(runtime))
    except BaseException as error:
        _restore_all([close], primary=error)
        raise


NATIVE_BACKEND = InferenceBackend(NAME, paired.NATIVE_BACKEND.capabilities, prepare_inference,
                                  paired.validate_inference, preflight=lifecycle.preflight_inference)
BACKEND = ResponseBackend(NAME, capabilities({}), prepare, paired.validate_options,
                          configure_capabilities=capabilities, preflight=paired.preflight)


def open_training(config, *, resume=None, **staged):
    return open_native_training(BACKEND, config, resume=resume, **staged)
