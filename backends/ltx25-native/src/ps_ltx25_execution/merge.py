"""Compose LTX text/connector LoRAs inside one native audiovisual runtime."""
from pathlib import Path

MODEL = "ltx-2.5"
# Each archive uses its own native factory and source identity.
PROFILES = {
    "ltx25_native_video_paired_field": (
        "ltx25-full-video-velocity-paired-form-v1", "ltx25-native-video-dit-attn1-attn2-qkvo-cycle28-v1",
    ),
    "ltx25_native_video_paired": (
        "ltx25-full-video-velocity-paired-form-v1", "ltx25-native-video-dit-attn1-attn2-qkvo-cycle28-v1",
    ),
    "ltx25_native_video_paired_field_joint2": (
        "ltx25-full-video-velocity-paired-form-v1", "ltx25-native-video-dit-attn1-attn2-qkvo-joint2-v1",
    ),
    "ltx25_native_video_paired_joint2": (
        "ltx25-full-video-velocity-paired-form-v1", "ltx25-native-video-dit-attn1-attn2-qkvo-joint2-v1",
    ),
    "ltx25_native_video": (
        "ltx25-native-full-video-velocity-frozen-neutral-audio-v3",
        "ltx25-native-gemma4-te4-video-connectors-r4-a4-v5",
    ),
    "ltx25_native_video95": (
        "ltx25-native-full-video-velocity-frozen-neutral-audio-pg0101-offset-storage-v1",
        "ltx25-native-gemma4-te4-video-connectors-r4-a4-offset-storage-v1",
    ),
}

JOINT2 = ("ltx25_native_video_paired_field_joint2", "ltx25_native_video_paired_joint2")
PAIRED = ("ltx25_native_video_paired_field", "ltx25_native_video_paired", *JOINT2)


def _cohort(spec):
    from ps_ltx25_native.contracts import MODEL_ID, MODEL_REVISION, digest

    identity, configuration = spec["identity"], spec["configuration"]
    profile = (identity["protocol"], configuration.get("source_profile"))
    if spec["backend"] in PAIRED:
        from particle_sliders.paired_profiles import ARCHIVED, FRESH, paired_profile
        stamp = paired_profile(FRESH if spec["backend"] in JOINT2 else ARCHIVED)
        if (profile != PROFILES[spec["backend"]] or configuration["architecture"] != stamp.geometry()
                or identity["model"].get("model_id") != MODEL_ID or identity["model"].get("revision") != MODEL_REVISION
                or identity["network_schema"].get("particles") != [[256, 4], "torch.float32"]):
            raise ValueError("Invalid particle bank, architecture or frozen LTX video model for this paired union")
        return digest(dict(spec, configuration={k:v for k,v in configuration.items() if k != "initialization"}))
    if (profile != PROFILES.get(spec["backend"])
            or (configuration.get("rank"), configuration.get("alpha")) != (4, 4.)
            or identity["model"].get("model_id") != MODEL_ID
            or identity["model"].get("revision") != MODEL_REVISION):
        raise ValueError("Expected an LTX 2.5 native rank-4 video adapter")
    schema = identity["network_schema"]
    count = len(schema) // 2
    names = {f"branches.{index}.{side}.weight" for index in range(count) for side in ("down", "up")}
    if not count or set(schema) != names:
        raise ValueError("LTX requires a complete ordered set of native projection pairs")
    for name, (shape, dtype) in schema.items():
        rank_dimension = 0 if name.endswith(".down.weight") else 1
        if len(shape) != 2 or shape[rank_dimension] != 4 or dtype != "torch.float32":
            raise ValueError(f"LTX requires native FP32 rank-4 matrices at {name}")
    # Inference strictly loads the saved parameters. Initialization records
    # describe where training started and legitimately differ between sliders.
    cfg = dict(configuration)
    cfg.pop("initialization")
    return digest(dict(spec, configuration=cfg))


def merge(request):
    from particle_slider_merging.native import raw_identity
    from particle_slider_merging.union import write_union

    if request["model"] != MODEL:
        raise ValueError("This provider merges LTX 2.5 adapters")
    return write_union(request, validate=lambda path, model: _cohort(raw_identity(path, PROFILES)))


def install(session, packets, weights):
    """Join the factors before their single native hook adds/casts each host delta."""
    import torch
    from particle_slider_merging.lora import concat_factors

    network = session.binding.network
    if hasattr(network, "particles"):
        # joint2 leaves each carry their own shared mixing net under "net.".
        if hasattr(network, "net"):
            from .paired_joint2 import install_paired_union
        else:
            from .paired import install_paired_union
        return install_paired_union(network, packets, weights)
    replacements = []
    for index, branch in enumerate(network.branches):
        prefix = f"branches.{index}."
        factors = [(packet["network"][prefix + "down.weight"], packet["network"][prefix + "up.weight"], w)
                   for packet, w in zip(packets, weights, strict=True)]
        a, b = concat_factors(factors, name=prefix.rstrip("."))
        down, up = branch.down, branch.up
        if a.shape[1] != down.in_features or b.shape[0] != up.out_features:
            raise ValueError("Merged factors differ from the native LTX projection")
        a = torch.nn.Parameter(a.to(down.weight), requires_grad=False)
        b = torch.nn.Parameter(b.to(up.weight), requires_grad=False)
        replacements.append((down, up, down.weight, up.weight, a, b))

    def restore():
        for down, up, old_a, old_b, _, _ in replacements:
            down.weight, up.weight = old_a, old_b
            down.out_features, up.in_features = old_a.shape[0], old_b.shape[1]

    try:
        for down, up, _, _, a, b in replacements:
            down.weight, up.weight = a, b
            down.out_features, up.in_features = a.shape[0], b.shape[1]
    except BaseException:
        restore()
        raise
    return restore


def open_merged(artifact, *, options=None, operation="render", required_geometry=None,
                required_backend=None, **inference_request):
    from particle_slider_merging.native import open_raw_union

    def identity(packet):
        spec = packet["specification"]
        allowed = (required_backend,) if isinstance(required_backend, str) else required_backend
        if allowed is not None and spec["backend"] not in allowed:
            raise ValueError("This LTX owner requires weights from its own native factory")
        if required_geometry is not None and spec["configuration"]["geometry"] != required_geometry:
            raise ValueError("The captured LTX geometry differs from the merged adapter")
        return _cohort(spec)

    return open_raw_union(Path(artifact), model=MODEL, backend_names=PROFILES, options=options,
                          operation=operation, install=install, identity=identity,
                          **inference_request)


merge.open_inference = open_merged
