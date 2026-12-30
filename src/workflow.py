"""Build the MiniMax-H3 ComfyUI prompt graph directly, in API format.

Why this exists rather than a JSON template
--------------------------------------------
Comfy-Org's official T2V/I2V templates (`Comfy-Org/workflow_templates`,
`video_minimax_h3_t2v.json` / `video_minimax_h3_i2v.json`) turn out to be the
SAME subgraph — "Image to Video (MiniMax H3)" — used both ways: whether it
runs t2va or fl2va is decided purely by whether `first_frame`/`last_frame`
are connected, per the subgraph's own note. That answers the "one workflow
or two" question decisively: one graph, and this module reproduces it.

The subgraph's UI-convenience nodes (`ComfySwitchNode`, `ComfyMathExpression`,
`PrimitiveInt`/`Float`/`Boolean`, `ResolutionSelector`) exist only to let a
human toggle things in the ComfyUI editor. None of them are needed to drive
the graph over the API — the Turbo-LoRA on/off branch, the step-count switch,
and the duration -> frame-grid math they implement are all trivial to redo in
plain Python, which is what this module does. That drops the worker's
runtime dependency to ComfyUI's own bundled nodes: `MiniMaxH3ImageToVideo` is
native as of ComfyUI 0.30.0, and everything else (UNETLoader, CLIPLoader,
VAELoader, LoraLoaderModelOnly, RandomNoise, KSamplerSelect, BasicScheduler,
BasicGuider, SamplerCustomAdvanced, VAEDecode, VAEDecodeAudio, CreateVideo,
SaveVideo, LoadImage) ships with ComfyUI core. The exceptions are opt-in:
`attention` adds AttentionBackendOverride, this repo's own custom node
(comfy_nodes/, copied into ComfyUI by the Dockerfile); long-video chaining
(build_chain_segment_workflow / build_stitch_workflow, at the bottom of
this file) uses the ComfyUI-MiniMaxH3-PrefixStream node pack, and frame
interpolation (add_interpolation) uses ComfyUI-Frame-Interpolation's
RIFE VFI node — both packs are self-fetched at worker boot
(src/node_packs.py), never on the legacy path.

Node graph (cross-checked against ComfyUI's own source —
comfy_extras/nodes_minimax_h3.py, nodes_video.py — not just the template):

    UNETLoader ────────────────┐
    CLIPLoader ─────────────┐  │
    VAELoader (video) ───┐  │  │
    VAELoader (audio) ─┐ │  │  │
                       │ │  │  ├─(turbo_mode)──> LoraLoaderModelOnly ─┐
                       │ │  │  └────────────────────────(no turbo)───┤
                       │ │  │                                        │
                       │ │  └──> MiniMaxH3ImageToVideo <──(prompt,   │
                       │ │       (first/last_frame optional)  size,  │
                       │ │              │         │           length)│
                       │ │        positive      LATENT               │
                       │ │              │         │                  │
                       │ │              v         v                  │
                       │ │         BasicGuider  SamplerCustomAdvanced │
                       │ │              │         ^  ^  ^   (model <─┘ here too)
                       │ │              └─GUIDER──┘  │  │
                       │ │      RandomNoise ──NOISE──┘  │
                       │ │      KSamplerSelect ─SAMPLER─┤
                       │ │      BasicScheduler ─SIGMAS──┘  (model <─ same branch)
                       │ │              │
                       │ │           output (LATENT, reused for both decodes)
                       │ │        ┌─────┴──────┐
                       │ │        v             v
                       │ └──> VAEDecode    VAEDecodeAudio <─┘
                       └───────────(vae)        (vae)
                                   │             │
                                   v             v
                                 CreateVideo(images, audio, fps=24)
                                   │
                                   v
                                 SaveVideo

`MiniMaxH3ImageToVideo.length` does NOT self-snap to the model's 17k+5 frame
grid (its schema just declares step=17 as a UI hint) — `frame_length()` below
reproduces the grid math the official template does via ComfyMathExpression:
`max(5, round(seconds*24)) + (5 - (that % 17)) % 17`.

Reference-to-Video (WORKER_MODE=r2v) is a second graph, build_r2v_workflow():
the same loaders and sampler chain around `MiniMaxH3ReferenceToVideo`
(ref2va checkpoint, up to 9 reference images, no first/last frame), after
Comfy-Org's video_minimax_h3_r2v.json template.

Open question: whether
BasicScheduler's steps needs a diffusers-style off-by-one adjustment, and
whether skipping MiniMaxH3SigmaShift (present in ComfyUI core but unused by
the official template) is actually fine. The second is settled by reading
ComfyUI 0.34.0: supported_models.MiniMaxH3 already defaults to shift 12 /
audio_shift 3, the node's own defaults, so it would be a no-op.
"""

from __future__ import annotations

# Model filenames — must match fkyyy/MiniMax-H3-comfy-slim exactly (see
# tools/make_comfy_slim_fork.py). These are also the official
# Comfy-Org filenames, unchanged, which is why the slim fork kept them as-is:
# whatever ComfyUI ships next expects these names in these directories.
UNET_NAME = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
CLIP_NAME = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
# Video VAE per request (`video_vae`). int8 is Comfy-Org's INT8+ConvRot
# decoder, which ComfyUI 0.36 detects from its quantization metadata and runs
# on comfy_kitchen's fused kernels; the encoder side (I2V first/last frames,
# R2V references) is unchanged. Both live in the slim forks so either can be
# chosen without a redeploy.
VAE_VIDEO_FILES = {
    "fp16": "minimax_h3_video_vae_fp16.safetensors",
    "int8": "minimax_h3_video_vae_int8_convrot.safetensors",
}
VAE_VIDEO_NAME = VAE_VIDEO_FILES["fp16"]
VAE_AUDIO_NAME = "minimax_h3_audio_vae_fp32.safetensors"
LORA_NAME = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"

# R2V (ref2va) — must match fkyyy/minimax-h3-comfy-r2v-slim (see
# tools/make_comfy_slim_fork.py --workflow r2v). CLIP and both
# VAEs are shared with fl2va. The official R2V template loads the int8 video
# VAE instead of fp16; the fp16 one is the same VAE at higher precision and
# is already proven on the i2v endpoint, so the r2v fork reuses it.
REF_UNET_NAME = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
# lightx2v's 8-step v1.1 (768p) ref2v Turbo LoRA. Comfy-Org only re-hosts the
# older 4-step v0.1 (trained at 544p); 8 steps is the better fidelity/speed
# point for reference-heavy prompts. Its pairing with the *pruned* ref2va
# build is unverified on this worker (ComfyUI's docs warn full-build LoRAs
# lose adaLN keys on pruned builds) — turbo is opt-in per request for now.
REF_LORA_NAME = "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors"

# Pika H3 Flex adapters (Comfy-Org/MiniMax-H3, loras/): a 6-step
# post-trained ALTERNATIVE to the Turbo LoRAs above — never stacked
# with them (Comfy-Org's template warns the output breaks when
# few-step LoRAs are layered onto Flex). The files are not in the
# slim forks; the worker downloads them at boot when
# config.SPEED_LORA == "flex" (storage.download_speed_lora).
FLEX_LORA_NAME = "pika_h3_flex_fl2va_v1_bf16.safetensors"
REF_FLEX_LORA_NAME = "pika_h3_flex_ref2va_v1_bf16.safetensors"
# Flex's own schedule, from the official ComfyUI template: sampler
# lcm plus these manual sigmas (7 values = 6 steps).
FLEX_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"
FLEX_STEPS = 6

# The official template runs the turbo branch at 8 steps. 4 was compared
# side by side against 8 (2026-09-24, same seeds, T2V and I2V at 480p/5s):
# same composition, motion and audio, slightly softer fur detail, ~40% less
# time — chosen as the default.
TURBO_STEPS = 4
BASE_STEPS = 20
# R2V: reference tokens ride along at every step, so few-step sampling
# under-applies them. 8 is what the LoRA is distilled for; 20 is the official
# R2V template's non-turbo default.
R2V_TURBO_STEPS = 8
R2V_BASE_STEPS = 20

FPS = 24
FRAME_GRID = 17
FRAME_OFFSET = 5
MIN_LENGTH = FRAME_OFFSET  # MiniMaxH3ImageToVideo.length schema: min=5
SECONDS_CEILING = 15       # model hard limit (matches the diffusers worker's config.py)


def frame_length(seconds: float, fps: int = FPS) -> int:
    """Seconds -> frame count on the model's `17k + 5` grid.

    The identity is the official ComfyMathExpression node's:
    `max(5, round(seconds*fps)) + (5 - (that % 17)) % 17`. Reproduced here in
    Python since the UI-convenience node isn't needed to drive the API.

    One deliberate deviation from the official node: that formula only rounds
    UP, so 15s lands on 362 frames (15.08s) — past the model's 15s ceiling,
    even though it is inside the "trained range 124-362" the node's own
    tooltip claims. The sibling diffusers worker's derive_num_frames()
    instead steps back to the nearest grid point at-or-under the ceiling
    (345 frames, 14.38s) so meta.frames matches API.md's table across both
    workers. This function does the same, on top of the official math.
    """
    base = max(MIN_LENGTH, round(seconds * fps))
    length = base + (FRAME_OFFSET - (base % FRAME_GRID)) % FRAME_GRID
    while length / fps > SECONDS_CEILING and length > MIN_LENGTH:
        length -= FRAME_GRID
    return length


def _shared_loaders(unet_name: str, video_vae: str = "fp16") -> dict[str, dict]:
    """Loader nodes common to both workflows: the diffusion model (fl2va or
    ref2va), the Qwen3-VL text encoder and both VAEs."""
    return {
        "unet_loader": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "clip_loader": {
            "class_type": "CLIPLoader",
            # type="minimax" selects the Qwen3-VL-derived conditioner path;
            # this is a fixed value for this model, not a user-facing choice.
            "inputs": {"clip_name": CLIP_NAME, "type": "minimax", "device": "default"},
        },
        "vae_loader_video": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": VAE_VIDEO_FILES[video_vae]},
        },
        "vae_loader_audio": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": VAE_AUDIO_NAME},
        },
    }


def _model_branch(
    nodes: dict,
    speed_lora: str,
    lora_name: str,
    flex_lora_name: str,
    extra_loras: list | None = None,
) -> list:
    """Adds the speed LoRA node when `speed_lora` is "turbo" or
    "flex" (the two are alternatives — never stacked), then the
    caller's extra LoRAs (as (name, strength) pairs) on top of it,
    and returns the MODEL ref the scheduler and guider read from.

    The extra chain is fed either by the three env-wired slots
    (handler._EXTRA_LORA_NAMES) or — when a request carries `loras` —
    by up to five per-request dynamic LoRAs in request order
    (config.MAX_DYN_LORAS); the node ids run lora_extra,
    lora_extra_2, ... either way."""
    model_ref = ["unet_loader", 0]
    if speed_lora in ("turbo", "flex"):
        nodes["lora"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": (
                    lora_name if speed_lora == "turbo" else flex_lora_name
                ),
                "strength_model": 1.0,
            },
        }
        model_ref = ["lora", 0]
    for i, (name, strength) in enumerate(extra_loras or []):
        if not name:
            continue
        node_id = "lora_extra" if i == 0 else f"lora_extra_{i + 1}"
        nodes[node_id] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": name,
                "strength_model": strength,
            },
        }
        model_ref = [node_id, 0]
    return model_ref


def _sampling_and_output(
    nodes: dict,
    model_ref: list,
    cond_node: str,
    seed: int,
    steps: int,
    scheduler: str,
    mute: bool,
    filename_prefix: str,
    attention: str | None = None,
    flex: bool = False,
) -> dict:
    """Sampler chain + decode + mux, identical for fl2va and ref2va: both
    conditioning nodes output [positive, LATENT] and the official templates
    sample them the same way."""
    # Model patches chain after the LoRA. `attention` is a ComfyUI-registered
    # backend name ("sage", "comfy_kitchen_int8"); None keeps the default.
    if attention:
        nodes["attention"] = {
            "class_type": "AttentionBackendOverride",
            "inputs": {"model": model_ref, "backend": attention},
        }
        model_ref = ["attention", 0]
    nodes["noise"] = {
        "class_type": "RandomNoise",
        "inputs": {"noise_seed": seed},
    }
    nodes["sampler_select"] = {
        "class_type": "KSamplerSelect",
        "inputs": {"sampler_name": "lcm" if flex else "res_multistep"},
    }
    if flex:
        # Flex runs on its own fixed sigma schedule: there is no
        # steps input — the 7 sigma values ARE the 6 steps.
        nodes["scheduler"] = {
            "class_type": "ManualSigmas",
            "inputs": {"sigmas": FLEX_SIGMAS},
        }
    else:
        nodes["scheduler"] = {
            "class_type": "BasicScheduler",
            "inputs": {
                "model": model_ref,
                "scheduler": scheduler,
                "steps": steps,
                "denoise": 1.0,
            },
        }
    nodes["guider"] = {
        "class_type": "BasicGuider",
        "inputs": {
            "model": model_ref,
            # MiniMaxH3ImageToVideo / MiniMaxH3ReferenceToVideo outputs are
            # [positive, LATENT] in that order (confirmed from the templates'
            # node.outputs arrays) — index 0 is the conditioning, not index 1.
            "conditioning": [cond_node, 0],
        },
    }
    nodes["sampler"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["noise", 0],
            "guider": ["guider", 0],
            "sampler": ["sampler_select", 0],
            "sigmas": ["scheduler", 0],
            "latent_image": [cond_node, 1],
        },
    }
    # Both decodes read the SAME sampler output — MiniMax-H3 denoises video
    # and audio latents in one packed sequence, so there is one LATENT to
    # split, not two separate sampling passes.
    nodes["vae_decode"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["sampler", 0], "vae": ["vae_loader_video", 0]},
    }
    create_video_inputs: dict = {
        "images": ["vae_decode", 0],
        "fps": float(FPS),
        "bit_depth": 8,
    }
    # mute skips only the audio VAE decode + mux — the packed video+audio
    # latent from `sampler` is identical either way (see the module docstring:
    # one denoising pass produces both), so this saves no diffusion time, only
    # the decode/encode tail. CreateVideo's `audio` input is optional in
    # ComfyUI core (comfy_extras/nodes_video.py), so omitting the key here is
    # enough — no silent-audio placeholder needed.
    if not mute:
        nodes["vae_decode_audio"] = {
            "class_type": "VAEDecodeAudio",
            "inputs": {"samples": ["sampler", 0], "vae": ["vae_loader_audio", 0]},
        }
        create_video_inputs["audio"] = ["vae_decode_audio", 0]
    nodes["create_video"] = {"class_type": "CreateVideo", "inputs": create_video_inputs}
    nodes["save_video"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["create_video", 0],
            "filename_prefix": filename_prefix,
            "format": "auto",
        },
    }
    return nodes


def build_workflow(
    prompt: str,
    width: int,
    height: int,
    seconds: float,
    seed: int,
    speed_lora: str = "turbo",
    steps: int | None = None,
    first_frame_name: str | None = None,
    last_frame_name: str | None = None,
    mute: bool = False,
    filename_prefix: str = "minimax_h3/output",
    attention: str | None = None,
    video_vae: str = "fp16",
    extra_loras: list | None = None,
) -> dict:
    """Build the ComfyUI API-format prompt dict for one T2V/I2V job.

    `first_frame_name` / `last_frame_name` are filenames already uploaded to
    ComfyUI's `input/` directory (via POST /upload/image — see
    src/comfy_client.py) — NOT raw image bytes. Passing neither selects t2va;
    passing either or both selects fl2va, exactly as the official template's
    subgraph does by connection presence. `steps` overrides the branch
    default (FLEX_STEPS/TURBO_STEPS/BASE_STEPS, by `speed_lora`) when the
    caller wants a specific NFE.

    Returns a plain dict of `{node_id: {"class_type": ..., "inputs": {...}}}`
    — the same shape POST /prompt expects as `{"prompt": <this>, ...}`. No
    JSON template is read; every node is built directly.
    """
    length = frame_length(seconds)

    nodes = _shared_loaders(UNET_NAME, video_vae)
    model_ref = _model_branch(
        nodes, speed_lora, LORA_NAME, FLEX_LORA_NAME, extra_loras
    )
    if steps is None:
        steps = (
            FLEX_STEPS if speed_lora == "flex"
            else TURBO_STEPS if speed_lora == "turbo" else BASE_STEPS
        )

    h3_inputs: dict = {
        "clip": ["clip_loader", 0],
        "vae": ["vae_loader_video", 0],
        "prompt": prompt,
        "width": width,
        "height": height,
        "length": length,
    }
    # Optional IMAGE inputs: omit the key entirely rather than sending null —
    # ComfyUI's API format treats a missing key as "not connected", which is
    # what selects t2va over fl2va inside MiniMaxH3ImageToVideo.
    if first_frame_name:
        nodes["load_first_frame"] = {
            "class_type": "LoadImage",
            "inputs": {"image": first_frame_name},
        }
        h3_inputs["first_frame"] = ["load_first_frame", 0]
    if last_frame_name:
        nodes["load_last_frame"] = {
            "class_type": "LoadImage",
            "inputs": {"image": last_frame_name},
        }
        h3_inputs["last_frame"] = ["load_last_frame", 0]

    nodes["h3"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": h3_inputs}

    return _sampling_and_output(
        nodes, model_ref, "h3", seed, steps, "simple", mute, filename_prefix,
        attention, flex=speed_lora == "flex",
    )


def ref_input_key(index: int) -> str:
    """API-format input key for the index-th reference image (0-based).

    MiniMaxH3ReferenceToVideo declares `ref_images` as an Autogrow input
    (TemplatePrefix, prefix="ref_image_", max=9); ComfyUI flattens Autogrow
    children into dotted keys, `ref_images.ref_image_0` .. `.ref_image_8`
    (comfy_api/latest/_io.py finalize_prefix, and the official
    video_minimax_h3_r2v.json template uses the same names). Not yet
    exercised against a live ComfyUI — if the first GPU run rejects the
    graph, this key format is the first thing to check.
    """
    return f"ref_images.ref_image_{index}"


def ref_video_input_key(index: int) -> str:
    """API-format input key for the index-th reference video (0-based).

    MiniMaxH3ReferenceToVideo declares `ref_videos` as an Autogrow input
    (TemplatePrefix, prefix="ref_video_", max=3), flattened the same way
    as ref_images: `ref_videos.ref_video_0` .. `.ref_video_2`. The value
    is a frame batch (IMAGE), not a VIDEO object — LoadVideo's output
    goes through GetVideoComponents first."""
    return f"ref_videos.ref_video_{index}"


def build_r2v_workflow(
    prompt: str,
    width: int,
    height: int,
    seconds: float,
    seed: int,
    ref_image_names: list[str],
    ref_video_names: list[str] | None = None,
    extra_loras: list | None = None,
    turbo: bool = False,
    speed_lora: str | None = None,
    steps: int | None = None,
    ref_image_size: str = "match",
    scheduler: str = "simple",
    mute: bool = False,
    filename_prefix: str = "minimax_h3/output",
    attention: str | None = None,
    video_vae: str = "fp16",
    context_latent_prefix: str | None = None,
    context_clip_index: int = 0,
    protected_frames: int = 0,
    cache_mode: str = "native",
    save_latent_prefix: str | None = None,
    save_latent_index: int = 0,
    unet_name: str = REF_UNET_NAME,
) -> dict:
    """Build the ComfyUI API-format prompt dict for one Reference-to-Video job.

    Mirrors Comfy-Org's video_minimax_h3_r2v.json: ref2va checkpoint, the
    same text encoder and VAEs as fl2va, MiniMaxH3ReferenceToVideo instead of
    MiniMaxH3ImageToVideo, and the same sampler chain. `ref_image_names` are
    filenames already uploaded to ComfyUI's input/ dir, in prompt order — the
    i-th one is what the prompt calls `<Picture i+1>`. The node has no
    first/last-frame inputs; continuity from a previous clip is done by
    passing its last frame as one of the references.

    `ref_image_size="match"` scales each reference to the generation's area;
    "max" keeps up to a 2048px short edge, which the node's own tooltip
    warns can be several times slower. `scheduler` defaults to the
    template's "simple"; its note says "beta"/"normal" tend to do better on
    reference-heavy prompts, so callers may pick them per request.
    """
    length = frame_length(seconds)

    # `speed_lora` names which few-step adapter to run ("turbo",
    # "flex" or "off"); when the caller doesn't pass one, the
    # long-standing per-request `turbo` flag decides between the
    # Turbo LoRA and no speed LoRA, as before.
    if speed_lora is None:
        speed_lora = "turbo" if turbo else "off"

    nodes = _shared_loaders(unet_name, video_vae)
    model_ref = _model_branch(
        nodes, speed_lora, REF_LORA_NAME, REF_FLEX_LORA_NAME,
        extra_loras,
    )
    if steps is None:
        steps = (
            FLEX_STEPS if speed_lora == "flex"
            else R2V_TURBO_STEPS if speed_lora == "turbo"
            else R2V_BASE_STEPS
        )

    r2v_inputs: dict = {
        "clip": ["clip_loader", 0],
        # Without the video VAE the references only condition the text
        # encoder, not the latent — the node's own docs say so. The audio
        # VAE only encodes reference audio, which this worker doesn't take,
        # but wiring it costs nothing since it is loaded for decode anyway.
        "vae": ["vae_loader_video", 0],
        "audio_vae": ["vae_loader_audio", 0],
        "prompt": prompt,
        "width": width,
        "height": height,
        "length": length,
        "ref_image_size": ref_image_size,
    }
    for i, name in enumerate(ref_image_names):
        node_id = f"load_ref_{i}"
        nodes[node_id] = {"class_type": "LoadImage", "inputs": {"image": name}}
        r2v_inputs[ref_input_key(i)] = [node_id, 0]

    for i, name in enumerate(ref_video_names or []):
        load_id = f"load_ref_video_{i}"
        comp_id = f"ref_video_components_{i}"
        nodes[load_id] = {"class_type": "LoadVideo", "inputs": {"file": name}}
        nodes[comp_id] = {
            "class_type": "GetVideoComponents",
            "inputs": {"video": [load_id, 0]},
        }
        # Only the frames are wired. The source soundtrack is deliberately
        # NOT passed as ref_video_audios: a ref-video job usually exists to
        # REPLACE the audio, and the node would otherwise treat the old
        # soundtrack as a reference to imitate. The node reads the frames
        # as a 24 fps sequence and truncates them to the generation length.
        r2v_inputs[ref_video_input_key(i)] = [comp_id, 0]

    nodes["h3"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": r2v_inputs}

    if context_latent_prefix or save_latent_prefix:
        # Long-chain segment (2026-12-16): same PrefixStream
        # wiring as the FL2VA chain segment.
        if attention:
            nodes["attention"] = {
                "class_type": "AttentionBackendOverride",
                "inputs": {"model": model_ref, "backend": attention},
            }
            model_ref = ["attention", 0]
        cond_ref = ["h3", 0]
        latent_ref = ["h3", 1]
        if context_latent_prefix:
            nodes["continuation_config"] = {
                "class_type": PREFIX_CONFIG_NODE,
                "inputs": {
                    "cache_mode": CACHE_MODE_NAMES[cache_mode],
                    "continuation_frames": str(protected_frames),
                },
            }
            nodes["load_context"] = {
                "class_type": PREFIX_LOAD_LATENT_NODE,
                "inputs": {
                    "latent_path": context_latent_prefix,
                    "clip_index": context_clip_index,
                },
            }
            nodes["applier"] = {
                "class_type": PREFIX_APPLIER_NODE,
                "inputs": {
                    "model": model_ref,
                    "conditioning": ["h3", 0],
                    "cache_config": ["continuation_config", 0],
                    "context_latent": ["load_context", 0],
                    "target_latent": ["h3", 1],
                },
            }
            model_ref = ["applier", 0]
            cond_ref = ["applier", 1]
            latent_ref = ["applier", 3]
        _chain_sampling_and_output(
            nodes, model_ref, cond_ref, latent_ref, seed, steps,
            mute, filename_prefix, flex=speed_lora == "flex",
            scheduler_name=scheduler,
        )
        if save_latent_prefix:
            nodes["save_latent"] = {
                "class_type": PREFIX_SAVE_LATENT_NODE,
                "inputs": {
                    "latent": ["sampler", 0],
                    "filename_prefix": save_latent_prefix,
                    "clip_index": save_latent_index,
                },
            }
        return nodes

    return _sampling_and_output(
        nodes, model_ref, "h3", seed, steps, scheduler, mute, filename_prefix,
        attention, flex=speed_lora == "flex",
    )


# The node whose output IS the job result — src/comfy_client.py looks this
# key up in the /history response to find the saved file.
OUTPUT_NODE_ID = "save_video"


# -- Long-video chaining (PrefixStream) + frame interpolation (RIFE) ---------
#
# Chaining runs as N+1 ordinary prompts inside one job (the handler
# drives them): one segment graph per long_segments entry, then one
# stitch graph. Cross-prompt state is the previous segment's joint
# AV latent, carried through the node pack's own file nodes —
# MiniMaxSaveLatent writes it under ComfyUI's output/ dir with a
# deterministic name ("<prefix>_<clip_index:05d>.safetensors") and
# MiniMaxLoadLatent reads it back in the next segment's graph.
#
# A continuation segment's graph inserts the pack's Continuation
# Config + Applier between MiniMaxH3ImageToVideo and the sampler
# chain, following the pack's official example workflow
# (examples/MiniMaxH3_PrefixStream_v1.0.json): the Applier takes the
# post-LoRA model, the H3 node's conditioning and target latent, and
# the loaded context latent; its outputs feed BasicScheduler (model),
# BasicGuider (model + conditioning) and SamplerCustomAdvanced
# (masked_latent). The Applier copies the context tail into the head
# of the target latent and protects it with a native denoise mask;
# the duplicated head is cut later, in the stitch graph, by
# MiniMaxLongVideoStitcher (pixel/waveform space, with luminance
# matching and audio crossfade).
#
# Node class names and input layouts below are from the pinned pack
# commit (src/node_packs.py): MiniMaxPrefixCacheConfig takes
# cache_mode + continuation_frames (a STRING on the frame grid);
# MiniMaxPrefixCacheApplier returns (model, conditioning, session,
# masked_latent); MiniMaxSaveLatent is an output node keyed by
# filename_prefix + clip_index; MiniMaxLoadLatent takes latent_path
# + clip_index; MiniMaxLongVideoStitcher takes trim_frames /
# crossfade_frames / luminance_match / luminance_fade_frames /
# crossfade_ms / fps plus prev/curr images+audio and returns
# (stitched_images, stitched_audio, total_frames).

PREFIX_CONFIG_NODE = "MiniMaxPrefixCacheConfig"
PREFIX_APPLIER_NODE = "MiniMaxPrefixCacheApplier"
PREFIX_SAVE_LATENT_NODE = "MiniMaxSaveLatent"
PREFIX_LOAD_LATENT_NODE = "MiniMaxLoadLatent"
PREFIX_STITCHER_NODE = "MiniMaxLongVideoStitcher"
RIFE_NODE = "RIFE VFI"
RIFE_DEFAULT_CKPT = "rife49.pth"

# Continuation lengths the pack's Continuation Config offers — the
# same 17k+5 frame grid as frame_length(), capped at the pack's max.
CONTEXT_FRAME_GRID = (5, 22, 39, 56, 73, 90, 107, 124, 141, 158, 175, 192)
# config.LONG_CHAIN_CACHE_MODE -> the Config node's combo strings.
CACHE_MODE_NAMES = {
    "native": "Native Masked AV (Recommended)",
    "safe": "Safe Native (Fallback)",
}


def context_frames_for(segment_frames: int, configured: int) -> int:
    """Largest continuation length (in frames) that fits a segment:
    the biggest CONTEXT_FRAME_GRID value at or under `configured`
    that is strictly shorter than the segment itself. 0 when even
    the smallest grid value does not fit — a segment that short
    cannot be continued into."""
    best = 0
    for value in CONTEXT_FRAME_GRID:
        if value <= configured and value < segment_frames:
            best = value
    return best


def _rife_node(frames_ref: list, ckpt_name: str) -> dict:
    """The RIFE VFI node (ComfyUI-Frame-Interpolation, pinned commit)
    at 2x. Every required input of the pinned version is spelled out
    — ComfyUI's API validation rejects a graph that omits one. The
    checkpoint file itself is downloaded by the node from the pack's
    GitHub release on first use."""
    return {
        "class_type": RIFE_NODE,
        "inputs": {
            "ckpt_name": ckpt_name,
            "frames": frames_ref,
            "clear_cache_after_n_frames": 10,
            "multiplier": 2,
            "fast_mode": True,
            "ensemble": True,
            "scale_factor": 1.0,
            "dtype": "float32",
            "torch_compile": False,
            "batch_size": 1,
        },
    }


def add_interpolation(nodes: dict, ckpt_name: str = RIFE_DEFAULT_CKPT) -> dict:
    """Insert RIFE 2x interpolation between VAEDecode and CreateVideo
    in an already-built graph (single-job graphs and the stitch graph
    share that tail shape), doubling CreateVideo's fps 24 -> 48.
    RIFE emits 2N-1 frames for N input frames, so the duration is
    unchanged. Audio is not touched: the decoded waveform muxes as-is
    and stays in sync. Mutates and returns `nodes`."""
    create_inputs = nodes["create_video"]["inputs"]
    nodes["interpolate"] = _rife_node(create_inputs["images"], ckpt_name)
    create_inputs["images"] = ["interpolate", 0]
    create_inputs["fps"] = float(FPS * 2)
    return nodes


def _chain_sampling_and_output(
    nodes: dict,
    model_ref: list,
    cond_ref: list,
    latent_ref: list,
    seed: int,
    steps: int,
    mute: bool,
    filename_prefix: str,
    flex: bool = False,
    scheduler_name: str = "simple",
) -> dict:
    """Sampler chain + decode + mux for chain segment graphs. Mirrors
    _sampling_and_output node for node, except the conditioning /
    latent / model refs are parameters (a continuation segment reads
    them from the Applier's outputs instead of the H3 node's) and the
    attention patch is the caller's job — it must wrap the model
    BEFORE the Applier sees it, not after."""
    nodes["noise"] = {
        "class_type": "RandomNoise",
        "inputs": {"noise_seed": seed},
    }
    nodes["sampler_select"] = {
        "class_type": "KSamplerSelect",
        "inputs": {"sampler_name": "lcm" if flex else "res_multistep"},
    }
    if flex:
        nodes["scheduler"] = {
            "class_type": "ManualSigmas",
            "inputs": {"sigmas": FLEX_SIGMAS},
        }
    else:
        nodes["scheduler"] = {
            "class_type": "BasicScheduler",
            "inputs": {
                "model": model_ref,
                "scheduler": scheduler_name,
                "steps": steps,
                "denoise": 1.0,
            },
        }
    nodes["guider"] = {
        "class_type": "BasicGuider",
        "inputs": {"model": model_ref, "conditioning": cond_ref},
    }
    nodes["sampler"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["noise", 0],
            "guider": ["guider", 0],
            "sampler": ["sampler_select", 0],
            "sigmas": ["scheduler", 0],
            "latent_image": latent_ref,
        },
    }
    nodes["vae_decode"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["sampler", 0], "vae": ["vae_loader_video", 0]},
    }
    create_video_inputs: dict = {
        "images": ["vae_decode", 0],
        "fps": float(FPS),
        "bit_depth": 8,
    }
    if not mute:
        nodes["vae_decode_audio"] = {
            "class_type": "VAEDecodeAudio",
            "inputs": {"samples": ["sampler", 0], "vae": ["vae_loader_audio", 0]},
        }
        create_video_inputs["audio"] = ["vae_decode_audio", 0]
    nodes["create_video"] = {"class_type": "CreateVideo", "inputs": create_video_inputs}
    nodes["save_video"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["create_video", 0],
            "filename_prefix": filename_prefix,
            "format": "auto",
        },
    }
    return nodes


def build_chain_segment_workflow(
    prompt: str,
    width: int,
    height: int,
    seconds: float,
    seed: int,
    speed_lora: str = "turbo",
    steps: int | None = None,
    first_frame_name: str | None = None,
    last_frame_name: str | None = None,
    mute: bool = False,
    filename_prefix: str = "minimax_h3/chain",
    attention: str | None = None,
    video_vae: str = "fp16",
    extra_loras: list | None = None,
    context_latent_prefix: str | None = None,
    context_clip_index: int = 0,
    protected_frames: int = 0,
    cache_mode: str = "native",
    save_latent_prefix: str | None = None,
    save_latent_index: int = 0,
) -> dict:
    """Build one segment graph of a long-video chain.

    The front half is build_workflow()'s graph unchanged (same
    loaders, LoRA branch, keyframe handling). Two additions:

    - When `context_latent_prefix` is set, this segment continues the
      clip whose joint AV latent MiniMaxSaveLatent wrote under that
      prefix at `context_clip_index`: MiniMaxLoadLatent +
      MiniMaxPrefixCacheConfig + MiniMaxPrefixCacheApplier are wired
      in and the sampler chain reads model/conditioning/latent from
      the Applier. `protected_frames` is the overlap length (already
      snapped to CONTEXT_FRAME_GRID by the caller via
      context_frames_for). Keyframes are the caller's responsibility:
      the Applier drops native keyframes inside the protected head,
      so the handler only passes them for the first segment.
    - When `save_latent_prefix` is set, a MiniMaxSaveLatent output
      node stores this segment's sampler latent under that prefix at
      `save_latent_index` for the next segment to continue from.
    """
    length = frame_length(seconds)

    nodes = _shared_loaders(UNET_NAME, video_vae)
    model_ref = _model_branch(
        nodes, speed_lora, LORA_NAME, FLEX_LORA_NAME, extra_loras
    )
    if steps is None:
        steps = (
            FLEX_STEPS if speed_lora == "flex"
            else TURBO_STEPS if speed_lora == "turbo" else BASE_STEPS
        )

    h3_inputs: dict = {
        "clip": ["clip_loader", 0],
        "vae": ["vae_loader_video", 0],
        "prompt": prompt,
        "width": width,
        "height": height,
        "length": length,
    }
    if first_frame_name:
        nodes["load_first_frame"] = {
            "class_type": "LoadImage",
            "inputs": {"image": first_frame_name},
        }
        h3_inputs["first_frame"] = ["load_first_frame", 0]
    if last_frame_name:
        nodes["load_last_frame"] = {
            "class_type": "LoadImage",
            "inputs": {"image": last_frame_name},
        }
        h3_inputs["last_frame"] = ["load_last_frame", 0]
    nodes["h3"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": h3_inputs}

    # The attention patch wraps the model before the Applier (or the
    # sampler chain) sees it — same net position as _sampling_and_output.
    if attention:
        nodes["attention"] = {
            "class_type": "AttentionBackendOverride",
            "inputs": {"model": model_ref, "backend": attention},
        }
        model_ref = ["attention", 0]

    cond_ref = ["h3", 0]
    latent_ref = ["h3", 1]
    if context_latent_prefix:
        nodes["continuation_config"] = {
            "class_type": PREFIX_CONFIG_NODE,
            "inputs": {
                "cache_mode": CACHE_MODE_NAMES[cache_mode],
                "continuation_frames": str(protected_frames),
            },
        }
        nodes["load_context"] = {
            "class_type": PREFIX_LOAD_LATENT_NODE,
            "inputs": {
                "latent_path": context_latent_prefix,
                "clip_index": context_clip_index,
            },
        }
        nodes["applier"] = {
            "class_type": PREFIX_APPLIER_NODE,
            "inputs": {
                "model": model_ref,
                "conditioning": ["h3", 0],
                "cache_config": ["continuation_config", 0],
                "context_latent": ["load_context", 0],
                "target_latent": ["h3", 1],
            },
        }
        model_ref = ["applier", 0]
        cond_ref = ["applier", 1]
        latent_ref = ["applier", 3]

    _chain_sampling_and_output(
        nodes, model_ref, cond_ref, latent_ref, seed, steps, mute,
        filename_prefix, flex=speed_lora == "flex",
    )

    if save_latent_prefix:
        nodes["save_latent"] = {
            "class_type": PREFIX_SAVE_LATENT_NODE,
            "inputs": {
                "latent": ["sampler", 0],
                "filename_prefix": save_latent_prefix,
                "clip_index": save_latent_index,
            },
        }
    return nodes


def build_stitch_workflow(
    segment_names: list[str],
    protected_frames: list[int],
    filename_prefix: str = "minimax_h3/output",
    mute: bool = False,
) -> dict:
    """Build the final stitch graph of a long-video chain.

    `segment_names` are the segment mp4s as uploaded back into
    ComfyUI's input/ dir (the handler round-trips them through
    /upload/image, the same route reference videos take, so LoadVideo
    finds them by name). Each segment after the first goes through
    MiniMaxLongVideoStitcher with trim_frames =
    protected_frames[i] — the duplicated continuation head — plus
    the pack's default seam handling (4-frame cosine crossfade,
    luminance matching, 15 ms audio crossfade). The accumulated
    result feeds CreateVideo -> SaveVideo under the node id
    "save_video", so the handler's fetch_output works unchanged.

    With mute=True no audio is wired at all (the segment files have
    no audio track to read)."""
    nodes: dict = {}
    images_ref: list | None = None
    audio_ref: list | None = None
    for i, name in enumerate(segment_names):
        nodes[f"load_seg_{i}"] = {
            "class_type": "LoadVideo",
            "inputs": {"file": name},
        }
        nodes[f"seg_comp_{i}"] = {
            "class_type": "GetVideoComponents",
            "inputs": {"video": [f"load_seg_{i}", 0]},
        }
        if i == 0:
            images_ref = [f"seg_comp_{i}", 0]
            if not mute:
                audio_ref = [f"seg_comp_{i}", 1]
            continue
        stitch_inputs: dict = {
            "trim_frames": protected_frames[i],
            "crossfade_frames": 4,
            "luminance_match": True,
            "luminance_fade_frames": 16,
            "crossfade_ms": 15.0,
            "fps": float(FPS),
            "prev_images": images_ref,
            "curr_images": [f"seg_comp_{i}", 0],
        }
        if not mute:
            stitch_inputs["prev_audio"] = audio_ref
            stitch_inputs["curr_audio"] = [f"seg_comp_{i}", 1]
        nodes[f"stitch_{i}"] = {
            "class_type": PREFIX_STITCHER_NODE,
            "inputs": stitch_inputs,
        }
        images_ref = [f"stitch_{i}", 0]
        if not mute:
            audio_ref = [f"stitch_{i}", 1]

    create_video_inputs: dict = {
        "images": images_ref,
        "fps": float(FPS),
        "bit_depth": 8,
    }
    if not mute:
        create_video_inputs["audio"] = audio_ref
    nodes["create_video"] = {"class_type": "CreateVideo", "inputs": create_video_inputs}
    nodes["save_video"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["create_video", 0],
            "filename_prefix": filename_prefix,
            "format": "auto",
        },
    }
    return nodes


# -- OBVPM minimal mode (comfyui-obvpm-timeline) ------------------------------
#
# One stateful take per job on a dedicated Ref2VA + Flex endpoint.
# The graph is the R2V graph with three changes: the raw length
# includes pinned scaffolding (trimmed by the save node), Apply Pins
# sits between MiniMaxH3ReferenceToVideo and the guider/sampler, and
# H3TrimAndSaveVideoWithMCtx writes the MP4 + .mctx.safetensors pair
# instead of CreateVideo/SaveVideo. Reference images ride every take
# exactly as in R2V, so identity references are present even when a
# parent take ends on closed eyes or an intense expression; the pin
# carries motion/pose/audio continuity from the parent's latents.
# Node class names and inputs are from the pinned pack commit in
# src/node_packs.py.

OBVPM_LOAD_NODE = "H3LoadMCtx"
OBVPM_PIN_SPEC_NODE = "H3MCtxPinSpec"
OBVPM_APPLY_PINS_NODE = "H3MCtxApplyPins"
OBVPM_SAVE_NODE = "H3TrimAndSaveVideoWithMCtx"
OBVPM_ASSEMBLE_NODE = "H3Assemble"
OBVPM_JOINT_LATENT_NODE = "H3JointLatent"
OBVPM_JOINT_CONDITIONING_NODE = "H3JointConditioning"
OBVPM_JOINT_AUDIO_MASK_NODE = "H3JointAudioMask"
OBVPM_CONTEXT_WINDOWS_NODE = "H3ContextWindows"
OBVPM_JOINT_RENDER_NODE = "H3JointRender"
OBVPM_LATENT_UPSCALER_NODE = "MinimaxH3LatentUpscaler3D"
OBVPM_LATENT_UPSCALER_NAME = (
    "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors")
OBVPM_OUTPUT_NODE_ID = "obvpm_save"
OBVPM_ASSEMBLE_OUTPUT_NODE_ID = "obvpm_assemble"
OBVPM_UPSCALE_OUTPUT_NODE_ID = "obvpm_upscale_render"
# Official refine engine preset ("vanilla 10 steps refine"):
# no speed LoRA, res_multistep/simple, denoise 0.2 is the pack
# docs' working value (0.2 starts at ~75% noise under H3's
# timestep shift 12). Context windows 5 s / 1.3 s overlap are
# the official workflow's widgets.
OBVPM_REFINE_STEPS = 10
OBVPM_REFINE_DENOISE = 0.2
OBVPM_REFINE_WINDOW_SECONDS = 5.0
OBVPM_REFINE_OVERLAP_SECONDS = 1.3


def obvpm_raw_frames(seconds: float, pin_count: int,
                     pin_window: int = 39) -> int:
    """Raw take length for a delivered target of `seconds`.

    Delivered frames = raw - pinned scaffolding, and raw must sit on
    the 17k+5 grid, so the target plus one window per pin is snapped
    UP to the grid: the delivered segment is never shorter than
    asked, at most 16 frames (0.67 s) longer."""
    target = frame_length(seconds) + pin_count * pin_window
    return target + (FRAME_OFFSET - (target % FRAME_GRID)) % FRAME_GRID


def _obvpm_pin_spec(mctx_ref: list, take_from: str, place: str,
                    pin_window: int, upstream_ref: list | None = None,
                    take_from_frame: int = 0) -> dict:
    inputs = {
        "mctx": mctx_ref,
        "window": str(pin_window),
        "take_from": take_from,
        "take_from_frame": take_from_frame,
        "place": place,
        "place_at_frame": 0,
        "audio_window": 0,
        "mode": "masked",
        "mask_ramp_frames": 0,
        "mask_ramp_edge": 0.0,
        "mask_hold": 0.0,
    }
    if upstream_ref is not None:
        inputs["pin_specs"] = upstream_ref
    return {"class_type": OBVPM_PIN_SPEC_NODE, "inputs": inputs}


def obvpm_steps(speed_lora: str, steps: int | None = None) -> int:
    """Step count for an OBVPM take: the request's, else the R2V
    default for the endpoint's speed LoRA."""
    if steps is not None:
        return steps
    return (
        FLEX_STEPS if speed_lora == "flex"
        else R2V_TURBO_STEPS if speed_lora == "turbo"
        else R2V_BASE_STEPS
    )


def build_obvpm_workflow(
    prompt: str,
    width: int,
    height: int,
    seconds: float,
    seed: int,
    ref_image_names: list[str],
    action: str,
    parent_clip: str | None = None,
    left_clip: str | None = None,
    right_clip: str | None = None,
    bridge_left_cut: int | None = None,
    bridge_right_cut: int | None = None,
    pin_window: int = 39,
    extra_loras: list | None = None,
    ref_image_size: str = "match",
    mute: bool = False,
    base_folder: str = "obvpm",
    filename_prefix: str = "take",
    metadata_json: str = "",
    attention: str | None = None,
    video_vae: str = "fp16",
    speed_lora: str = "flex",
    steps: int | None = None,
    scheduler_name: str = "simple",
    unet_name: str = REF_UNET_NAME,
) -> dict:
    """Build one OBVPM take graph (root / extend / bridge).

    `parent_clip` / `left_clip` / `right_clip` are output-relative
    MP4 paths whose .mctx.safetensors sidecars sit beside them (the
    handler downloads each pair into ComfyUI's output folder first).
    `speed_lora` follows the endpoint's SPEED_LORA exactly as R2V:
    flex = Ref2VA Flex LoRA + lcm + ManualSigmas (6 steps), turbo =
    Ref2V Turbo LoRA (8 steps), off = base schedule (20 steps).
    The graph must never name a LoRA file the boot fetch did not
    download for that setting."""
    pin_count = {"root": 0, "extend": 1, "bridge": 2}[action]
    length = obvpm_raw_frames(seconds, pin_count, pin_window)

    nodes = _shared_loaders(unet_name, video_vae)
    model_ref = _model_branch(
        nodes, speed_lora, REF_LORA_NAME, REF_FLEX_LORA_NAME,
        extra_loras)
    if attention:
        nodes["attention"] = {
            "class_type": "AttentionBackendOverride",
            "inputs": {"model": model_ref, "backend": attention},
        }
        model_ref = ["attention", 0]

    r2v_inputs: dict = {
        "clip": ["clip_loader", 0],
        "vae": ["vae_loader_video", 0],
        "audio_vae": ["vae_loader_audio", 0],
        "prompt": prompt,
        "width": width,
        "height": height,
        "length": length,
        "ref_image_size": ref_image_size,
    }
    for i, name in enumerate(ref_image_names):
        node_id = f"load_ref_{i}"
        nodes[node_id] = {"class_type": "LoadImage",
                          "inputs": {"image": name}}
        r2v_inputs[ref_input_key(i)] = [node_id, 0]
    nodes["h3"] = {"class_type": "MiniMaxH3ReferenceToVideo",
                   "inputs": r2v_inputs}

    apply_inputs: dict = {
        "conditioning": ["h3", 0],
        "latent": ["h3", 1],
        "snap_window_down_to_available": False,
        "freeze_audio": False,
        "masked_audio_feather": 8,
        "audio_denoise": 0.0,
    }
    if action == "extend":
        # The loader's convenience pin grid-shifts an off-grid tail
        # to the nearest latent-grade cut itself.
        nodes["load_parent"] = {
            "class_type": OBVPM_LOAD_NODE,
            "inputs": {
                "clip": parent_clip,
                "create_pins": "extend (pin tail)",
                "pin_window": str(pin_window),
            },
        }
        apply_inputs["pin_specs"] = ["load_parent", 1]
    elif action == "bridge":
        nodes["load_left"] = {
            "class_type": OBVPM_LOAD_NODE,
            "inputs": {"clip": left_clip, "create_pins": "none",
                       "pin_window": str(pin_window)},
        }
        nodes["load_right"] = {
            "class_type": OBVPM_LOAD_NODE,
            "inputs": {"clip": right_clip, "create_pins": "none",
                       "pin_window": str(pin_window)},
        }
        # Explicit at_frame cuts, pre-shifted by the handler onto
        # the 17-frame latent grid (a right take made by extending
        # has a 39-frame pinned head, so its head window cannot
        # start at delivered frame 0).
        nodes["pin_left"] = _obvpm_pin_spec(
            ["load_left", 0], "at_frame", "before", pin_window,
            take_from_frame=bridge_left_cut or 0)
        nodes["pin_right"] = _obvpm_pin_spec(
            ["load_right", 0], "at_frame", "after", pin_window,
            upstream_ref=["pin_left", 0],
            take_from_frame=bridge_right_cut or pin_window)
        apply_inputs["pin_specs"] = ["pin_right", 0]
    nodes["apply_pins"] = {"class_type": OBVPM_APPLY_PINS_NODE,
                           "inputs": apply_inputs}

    nodes["noise"] = {"class_type": "RandomNoise",
                      "inputs": {"noise_seed": seed}}
    if speed_lora == "flex":
        nodes["sampler_select"] = {"class_type": "KSamplerSelect",
                                   "inputs": {"sampler_name": "lcm"}}
        nodes["scheduler"] = {"class_type": "ManualSigmas",
                              "inputs": {"sigmas": FLEX_SIGMAS}}
    else:
        nodes["sampler_select"] = {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": "res_multistep"},
        }
        nodes["scheduler"] = {
            "class_type": "BasicScheduler",
            "inputs": {
                "model": model_ref,
                "scheduler": scheduler_name,
                "steps": obvpm_steps(speed_lora, steps),
                "denoise": 1.0,
            },
        }
    nodes["guider"] = {
        "class_type": "BasicGuider",
        "inputs": {"model": model_ref,
                   "conditioning": ["apply_pins", 0]},
    }
    nodes["sampler"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["noise", 0],
            "guider": ["guider", 0],
            "sampler": ["sampler_select", 0],
            "sigmas": ["scheduler", 0],
            "latent_image": ["apply_pins", 1],
        },
    }
    nodes["vae_decode"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["sampler", 0],
                   "vae": ["vae_loader_video", 0]},
    }
    save_inputs: dict = {
        "samples": ["sampler", 0],
        "images": ["vae_decode", 0],
        "base_folder": base_folder,
        "filename_prefix": filename_prefix,
        "crf": 19,
        # Store the conditioning cache (.cond.safetensors) beside
        # the take pair: the whole-sequence upscale/refine
        # samples each clip again under the exact conditioning
        # it was generated with, and the pack refuses a clip
        # without one — it cannot be rebuilt afterwards. The
        # conditioning wired here is Apply Pins' output, exactly
        # as the official workflow wires it.
        "save_conditioning": True,
        "conditioning": ["apply_pins", 0],
        "pins": ["apply_pins", 2],
        "metadata": metadata_json,
    }
    if not mute:
        nodes["vae_decode_audio"] = {
            "class_type": "VAEDecodeAudio",
            "inputs": {"samples": ["sampler", 0],
                       "vae": ["vae_loader_audio", 0]},
        }
        save_inputs["audio"] = ["vae_decode_audio", 0]
    nodes[OBVPM_OUTPUT_NODE_ID] = {
        "class_type": OBVPM_SAVE_NODE,
        "inputs": save_inputs,
    }
    return nodes


def build_obvpm_assemble_workflow(
    clip_paths: list[str],
    filename_prefix: str,
    crf: int = 19,
) -> dict:
    """Assemble selected takes into one MP4 by smart-cut.

    `clip_paths` are output-relative MP4 paths with sidecars beside
    them; seam cuts are derived from the sidecars by the node."""
    return {
        OBVPM_ASSEMBLE_OUTPUT_NODE_ID: {
            "class_type": OBVPM_ASSEMBLE_NODE,
            "inputs": {
                "sequence": "\n".join(clip_paths),
                "filename_prefix": filename_prefix,
                "crf": crf,
            },
        }
    }


def build_obvpm_upscale_workflow(
    clip_paths: list[str],
    seed: int,
    filename_prefix: str,
    base_folder: str = "obvpm",
    target_megapixels: float = 2.0,
    refine_amount: float = OBVPM_REFINE_DENOISE,
    refine_steps: int = OBVPM_REFINE_STEPS,
    unet_name: str = REF_UNET_NAME,
    attention: str | None = None,
) -> dict:
    """Whole-sequence latent upscale + joint refine graph.

    Reproduces the official workflow's upscale branch
    (h3_obvpm_timeline_r2v_v0.1.4-007A): Join Latents lays the
    selected takes onto one joint AV latent, the video stream
    is latent-upscaled (temporal chunking ON — the pack refuses
    the run without it), the audio stream is held exact by the
    Joint Audio Mask (audio_denoise 0, so the soundtrack comes
    out as generated), and the joint is refined in overlapping
    context windows under each clip's own saved conditioning
    (H3 Joint Conditioning reads each take's .cond beside its
    MP4; a take without one is refused by name). Joint Render
    decodes the refined joint into one finished MP4.

    The refine model is the plain checkpoint — no Flex/Turbo
    speed LoRA and no per-request dynamic LoRAs, matching the
    official "vanilla 10 steps refine" engine preset. The video
    VAE is fp16 (the official upscale branch loads fp16 for
    final quality even when generation used int8).

    `clip_paths` are output-relative MP4 paths with .mctx and
    .cond sidecars beside them (the handler downloads each
    triplet into ComfyUI's output folder first).
    """
    nodes = _shared_loaders(unet_name, "fp16")
    # The text encoder is not needed: conditioning comes from
    # the takes' .cond files. Drop the CLIP loader so ComfyUI
    # does not load 15 GB of encoder for nothing.
    del nodes["clip_loader"]
    model_ref = ["unet_loader", 0]
    if attention:
        nodes["attention"] = {
            "class_type": "AttentionBackendOverride",
            "inputs": {"model": model_ref, "backend": attention},
        }
        model_ref = ["attention", 0]
    nodes["context_windows"] = {
        "class_type": OBVPM_CONTEXT_WINDOWS_NODE,
        "inputs": {
            "model": model_ref,
            "window_seconds": OBVPM_REFINE_WINDOW_SECONDS,
            "overlap_seconds": OBVPM_REFINE_OVERLAP_SECONDS,
        },
    }
    model_ref = ["context_windows", 0]

    nodes["joint"] = {
        "class_type": OBVPM_JOINT_LATENT_NODE,
        "inputs": {"sequence": "\n".join(clip_paths)},
    }
    nodes["joint_conditioning"] = {
        "class_type": OBVPM_JOINT_CONDITIONING_NODE,
        "inputs": {"layout": ["joint", 1]},
    }
    nodes["separate_av"] = {
        "class_type": "LTXVSeparateAVLatent",
        "inputs": {"av_latent": ["joint", 0]},
    }
    nodes["latent_upscaler"] = {
        "class_type": OBVPM_LATENT_UPSCALER_NODE,
        "inputs": {
            "latent": ["separate_av", 0],
            "model_name": OBVPM_LATENT_UPSCALER_NAME,
            "mode": "megapixels",
            "mode.megapixels": target_megapixels,
            "align": 32,
            "enable_temporal_chunking": True,
            "force_unload": True,
            "device": "cuda",
            "precision": "fp16",
        },
    }
    nodes["concat_av"] = {
        "class_type": "LTXVConcatAVLatent",
        "inputs": {
            "video_latent": ["latent_upscaler", 0],
            "audio_latent": ["separate_av", 1],
        },
    }
    nodes["joint_audio_mask"] = {
        "class_type": OBVPM_JOINT_AUDIO_MASK_NODE,
        "inputs": {
            "latent": ["concat_av", 0],
            "audio_denoise": 0.0,
        },
    }
    nodes["noise"] = {"class_type": "RandomNoise",
                      "inputs": {"noise_seed": seed}}
    nodes["sampler_select"] = {
        "class_type": "KSamplerSelect",
        "inputs": {"sampler_name": "res_multistep"},
    }
    nodes["scheduler"] = {
        "class_type": "BasicScheduler",
        "inputs": {
            "model": model_ref,
            "scheduler": "simple",
            "steps": refine_steps,
            "denoise": refine_amount,
        },
    }
    nodes["guider"] = {
        "class_type": "BasicGuider",
        "inputs": {"model": model_ref,
                   "conditioning": ["joint_conditioning", 0]},
    }
    nodes["sampler"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["noise", 0],
            "guider": ["guider", 0],
            "sampler": ["sampler_select", 0],
            "sigmas": ["scheduler", 0],
            "latent_image": ["joint_audio_mask", 0],
        },
    }
    nodes[OBVPM_UPSCALE_OUTPUT_NODE_ID] = {
        "class_type": OBVPM_JOINT_RENDER_NODE,
        "inputs": {
            "samples": ["sampler", 0],
            "vae": ["vae_loader_video", 0],
            "audio_vae": ["vae_loader_audio", 0],
            "conditioning": ["joint_conditioning", 0],
            # Render the source soundtrack: the audio mask held
            # it exact, and the official graph wires the joint's
            # audio stream here as well.
            "source_audio": ["separate_av", 1],
            "layout": ["joint", 1],
            "base_folder": base_folder,
            "filename_prefix": filename_prefix,
            "crf": 19,
            "window_seconds": OBVPM_REFINE_WINDOW_SECONDS,
        },
    }
    return nodes
