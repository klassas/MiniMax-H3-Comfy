"""Configuration and defaults for the MiniMax-H3 ComfyUI worker.

Mirrors the earlier diffusers worker's field names and defaults wherever the two
workers share a concept (validation limits, S3, Pod on-demand mode), so
API.md's contract and the on-demand deploy path both carry over unchanged.
Fields that only make sense for the diffusers Modular Pipeline (FP8 flags,
ComponentsManager offload, LORA_ALPHA/LORA_SCALE, sigma shifts) are dropped —
this worker's checkpoint is pre-quantized (int8/nvfp4) and its Turbo LoRA
pairing is fixed, both baked into fkyyy/MiniMax-H3-comfy-slim itself rather
than chosen at runtime.
"""

import os


def _env_bool(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


# -- Model / ComfyUI process ──────────────────────────────────────────────────
# Lowercase deliberately — see src/model_link.py's REPO_ID comment. Must match
# the literal string configured in the RunPod endpoint's Model field, not the
# Hub's mixed-case canonical id.
HF_REPO = os.getenv(
    "HF_REPO",
    "fkyyy/minimax-h3-comfy-r2v-slim"
    if os.getenv("WORKER_MODE", "i2v").strip().lower() == "r2v"
    else "fkyyy/minimax-h3-comfy-slim",
)
# Where the Dockerfile installs ComfyUI itself (core only, no models baked
# in — weights come from Model Cache via src/model_link.py at runtime).
COMFY_DIR = os.getenv("COMFY_DIR", "/opt/ComfyUI")
COMFY_HOST = os.getenv("COMFY_HOST", "127.0.0.1")
COMFY_PORT = int(os.getenv("COMFY_PORT", "8188"))
# Cold start: ComfyUI's own process boot (before any model weights load —
# those load lazily per-prompt) plus this worker's model_link.py symlinking.
COMFY_BOOT_TIMEOUT_S = int(os.getenv("COMFY_BOOT_TIMEOUT_S", "120"))
# Per-job ceiling: first prompt after boot pays weight-load time on top of
# inference, so this is generous relative to steady-state generation time.
COMFY_INFERENCE_TIMEOUT_S = int(os.getenv(
    "COMFY_INFERENCE_TIMEOUT_S",
    # R2V defaults to 20 non-turbo steps plus reference tokens; a 768p/10s
    # clip can plausibly run past 10 minutes.
    "1800" if os.getenv("WORKER_MODE", "i2v").strip().lower() == "r2v" else "600",
))
# A known ComfyUI 0.30.x regression around pinned-memory allocation has been
# reported fixed by --disable-pinned-memory. Off by default until confirmed
# either way against the pinned COMFYUI_VERSION — flip via env var without
# a rebuild if cold starts show it.
COMFY_DISABLE_PINNED_MEMORY = _env_bool("COMFY_DISABLE_PINNED_MEMORY", "0")

# ComfyUI 0.36's model compiler (malloc graphs + CUDA graphs) is on by
# default. Escape hatch, without a rebuild, if it misbehaves with this
# worker's model patch (the attention override).
COMFY_DISABLE_COMPILER = _env_bool("COMFY_DISABLE_COMPILER", "0")

# Whether to route through the unofficial 8-step Turbo LoRA baked into the
# slim fork. Off would mean 20 NFE at the base checkpoint's own schedule —
# unvalidated on this worker and
# not exposed to clients; this is a deploy-time toggle, not a request field.
TURBO_MODE = _env_bool("TURBO_MODE", "1")

# Which speed LoRA to run: "turbo" (the baked-in few-step LoRA),
# "flex" (Pika H3 Flex — 6 steps on its own manual sigma schedule
# with the lcm sampler; the adapter files are NOT in the Model
# Cache snapshot, the worker fetches them itself at boot, see
# storage.download_speed_lora), or "off" (no speed LoRA, the base
# checkpoint's own schedule). Deploy-time only, like TURBO_MODE.
# When SPEED_LORA is unset, TURBO_MODE picks between turbo and
# off, exactly as before.
_SPEED_LORA_RAW = os.getenv("SPEED_LORA", "").strip().lower()
if _SPEED_LORA_RAW in ("turbo", "flex", "off"):
    SPEED_LORA = _SPEED_LORA_RAW
elif _SPEED_LORA_RAW:
    raise ValueError(
        f"SPEED_LORA must be 'turbo', 'flex' or 'off', got {_SPEED_LORA_RAW!r}"
    )
else:
    SPEED_LORA = "turbo" if TURBO_MODE else "off"

# Which workflow this deployment serves. One image, two endpoints:
#   i2v — T2V/I2V via fl2va (the original endpoint, Model field
#         fkyyy/minimax-h3-comfy-slim)
#   r2v — Reference-to-Video via ref2va (a separate endpoint whose Model
#         field is fkyyy/minimax-h3-comfy-r2v-slim, ~41 GiB)
# The two are kept apart rather than merged into one 64 GB repo: the
# diffusers sibling's 75 GB fork stalled forever in Model Cache's "pending
# download" state, and one endpoint serving both would swap a ~20 GB
# diffusion model in and out of VRAM whenever requests alternate.
WORKER_MODE = os.getenv("WORKER_MODE", "i2v").strip().lower()

# Diffusion model filename for r2v-mode graphs. Default is the ref2va
# checkpoint in fkyyy's r2v slim fork; the OBVPM hybrid endpoint sets
# this to the hybrid file in its own Cached model repo
# (klassas/minimax-h3-obvpm-hybrid-slim) so dialogue quality follows
# the fl2va base while references still work. The named file must
# exist under diffusion_models/ in the endpoint's Cached model repo.
REF_UNET_NAME = os.getenv(
    "REF_UNET_NAME",
    "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
).strip()
if WORKER_MODE not in ("i2v", "r2v"):
    raise ValueError(f"WORKER_MODE must be 'i2v' or 'r2v', got {WORKER_MODE!r}")

# R2V's Turbo LoRA is a per-request choice (the graph is rebuilt per job, so
# it costs nothing to switch), unlike TURBO_MODE above. Off by default, same
# as the official R2V template: ComfyUI's own docs warn that a few-step
# turbo "can barely apply references" — faces and poses drift — so fidelity
# wins over speed unless the caller opts in.
R2V_TURBO_DEFAULT = _env_bool("R2V_TURBO_DEFAULT", "0")

# OBVPM minimal mode (2026-12-27): a dedicated Ref2VA + Flex endpoint
# serves stateful takes (root / extend / bridge / assemble) through
# comfyui-obvpm-timeline. It is deliberately deploy-time gated: the
# OBVPM pack must not share a ComfyUI session with PrefixStream,
# whose PackedLayout patch OBVPM refuses, so node_packs installs a
# different pack set when this is on. Legacy endpoints leave it off
# and keep the current long-chain behaviour byte-for-byte.
OBVPM_ENABLED = _env_bool("OBVPM_ENABLED", "0")
# Masked pins are only legal on the shared AV grid; 39 frames is the
# pack's everyday window and the only minimal-mode choice for now.
OBVPM_PIN_WINDOW = 39
OBVPM_MAX_SEQUENCE = int(os.getenv("OBVPM_MAX_SEQUENCE", "12"))
OBVPM_MAX_VIDEO_BYTES = int(os.getenv(
    "OBVPM_MAX_VIDEO_BYTES", str(500 * 1024 * 1024)))
OBVPM_MAX_MCTX_BYTES = int(os.getenv(
    "OBVPM_MAX_MCTX_BYTES", str(256 * 1024 * 1024)))
# Whole-sequence latent upscale/refine (2026-12-30). Each take's
# conditioning cache (.cond.safetensors, written beside the take
# pair since the upscale action landed) is comparable to the
# latents in size, dominated by the reference images' share.
OBVPM_MAX_COND_BYTES = int(os.getenv(
    "OBVPM_MAX_COND_BYTES", str(256 * 1024 * 1024)))
# Default upscale target in megapixels (the official workflow's
# preset): 480p (960x544, 0.52 MP) -> ~2 MP is a ~2x linear
# upscale, the factor the latent upscaler was trained at.
OBVPM_UPSCALE_MEGAPIXELS = float(os.getenv(
    "OBVPM_UPSCALE_MEGAPIXELS", "2.0"))

MAX_REF_IMAGES = 9          # MiniMaxH3ReferenceToVideo's ref_images max
MAX_REF_VIDEOS = 3          # MiniMaxH3ReferenceToVideo's ref_videos max
REF_IMAGE_SIZES = ("match", "max")
R2V_SCHEDULERS = ("simple", "beta", "normal")

# Per-request `attention` (comfy_nodes/attention_backend). "default" is
# whatever ComfyUI picks at startup (PyTorch SDPA on this image); the others
# map to ComfyUI's registered backend names. Off until a same-seed A/B
# confirms quality holds; flip with the env var rather than a rebuild.
ATTENTION_BACKENDS = {
    "default": None,
    "sage": "sage",
    "ck_int8": "comfy_kitchen_int8",
}
ATTENTION_DEFAULT = os.getenv("ATTENTION_DEFAULT", "default").strip().lower()
if ATTENTION_DEFAULT not in ATTENTION_BACKENDS:
    raise ValueError(f"ATTENTION_DEFAULT must be one of {list(ATTENTION_BACKENDS)}, got {ATTENTION_DEFAULT!r}")

# Per-request `video_vae` default ("fp16" or "int8", workflow.VAE_VIDEO_FILES).
# int8 needs a slim-fork snapshot that carries the INT8 VAE file; the handler
# rejects the job up front if the linked models/vae/ dir lacks it.
VIDEO_VAES = ("fp16", "int8")
VIDEO_VAE_DEFAULT = os.getenv("VIDEO_VAE_DEFAULT", "fp16").strip().lower()
if VIDEO_VAE_DEFAULT not in VIDEO_VAES:
    raise ValueError(f"VIDEO_VAE_DEFAULT must be one of {list(VIDEO_VAES)}, got {VIDEO_VAE_DEFAULT!r}")

MODEL_TAG = os.getenv("MODEL_TAG", "minimax-h3-comfy")


def model_tag(turbo: bool | None = None) -> str:
    parts = [MODEL_TAG]
    if WORKER_MODE == "r2v":
        parts.append("r2v")
        if OBVPM_ENABLED:
            parts.append("obvpm")
        if turbo:
            parts.append(
                "flex-6step" if SPEED_LORA == "flex" else "turbo-8step"
            )
    elif SPEED_LORA == "flex":
        parts.append("flex-6step")
    elif TURBO_MODE:
        parts.append("turbo-8step")
    return "-".join(parts)


# -- Inference defaults ───────────────────────────────────────────────────────
DEFAULT_WIDTH = int(os.getenv("DEFAULT_WIDTH", "960"))
DEFAULT_HEIGHT = int(os.getenv("DEFAULT_HEIGHT", "544"))
DEFAULT_FPS = 24
DEFAULT_SECONDS = 5
# 6 with the Flex LoRA (its manual sigma schedule is 6 steps), 4
# with the 8-step Turbo LoRA (compared against 8 on 2026-09-24 and
# judged good enough for ~40% less time per clip, see
# workflow.TURBO_STEPS), 20 with no speed LoRA.
DEFAULT_STEPS = int(os.getenv(
    "DEFAULT_STEPS",
    "6" if SPEED_LORA == "flex"
    else "4" if SPEED_LORA == "turbo" else "20",
))
DEFAULT_CFG_SCALE = 1.0   # accepted for interface parity, NOT used
DEFAULT_SEED = -1

MOD_VALUE = 32
FRAME_MOD = 17
FRAME_OFFSET = 5

# -- Resolution presets — identical to the sibling diffusers worker's table --
RESOLUTION_PRESETS = {
    "768p":          (1344, 768),
    "768p-portrait": (768, 1344),
    "720p":          (1344, 768),   # alias
    "720p-portrait": (768, 1344),   # alias
    "square":        (992, 992),
    "480p":          (960, 544),
    "480p-portrait": (544, 960),
}

# -- Limits ───────────────────────────────────────────────────────────────────
SECONDS_CEILING = 15
MAX_SECONDS = min(int(os.getenv("MAX_SECONDS", "10")), SECONDS_CEILING)
# The model is trained on 124-362 frames (5.17-15 s), so 5 is the default
# floor. The node itself accepts any length on the 17n+5 grid from 5 frames
# up; MIN_SECONDS lowers the floor for experiments below the trained range
# (1 s -> 39 frames, 2 s -> 56, 3 s -> 73, 4 s -> 107). Quality there is not
# guaranteed.
TRAINED_MIN_SECONDS = 5
MIN_SECONDS = max(1, min(int(os.getenv("MIN_SECONDS", str(TRAINED_MIN_SECONDS))), MAX_SECONDS))
ALLOWED_FPS = {24}
MAX_STEPS = 60
MAX_PROMPT_LENGTH = 7000
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 8192 * 8192
MAX_RESOLUTION_AREA = int(os.getenv("MAX_RESOLUTION_AREA", str(1032192)))
MIN_DIMENSION = 128
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "4"))
IMAGE_DOWNLOAD_TIMEOUT = 10
MAX_VIDEO_BYTES = 200 * 1024 * 1024
VIDEO_DOWNLOAD_TIMEOUT = 120
UPLOAD_TIMEOUT = 60

# Same rationale as the sibling worker: the checkpoint is guidance-distilled,
# so these are validated for client-compatibility then dropped.
IGNORED_PARAMS = ("negative_prompt", "cfg_scale", "image_strength")
# R2V-only fields an i2v endpoint accepts and drops (ref_images itself is
# rejected outright there — silently ignoring references would hand back a
# video that looks nothing like what was asked for).
R2V_ONLY_PARAMS = ("turbo", "ref_image_size", "scheduler")

# -- S3 / object storage ──────────────────────────────────────────────────────
S3_ENDPOINT = os.getenv("S3_ENDPOINT", "")
S3_REGION = os.getenv("S3_REGION", "auto")
S3_ACCESS_KEY_ID = os.getenv("S3_ACCESS_KEY_ID", "")
S3_SECRET_ACCESS_KEY = os.getenv("S3_SECRET_ACCESS_KEY", "")
S3_BUCKET_DEFAULT = os.getenv("S3_BUCKET_DEFAULT", "")
S3_PUBLIC_BASE_URL = os.getenv("S3_PUBLIC_BASE_URL", "")

# -- On-demand Pod mode (SERVE_MODE=api, see src/watchdog.py) ─────────────────
SERVE_MODE = os.getenv("SERVE_MODE", "serverless")
POD_API_PORT = os.getenv("POD_API_PORT", "8000")
POD_IDLE_TIMEOUT_S = int(os.getenv("POD_IDLE_TIMEOUT_S", "180"))
POD_MAX_LIFETIME_S = int(os.getenv("POD_MAX_LIFETIME_S", "10800"))
RUNPOD_POD_ID = os.getenv("RUNPOD_POD_ID", "")
RUNPOD_API_KEY = os.getenv("RUNPOD_API_KEY", "")


# -- Extra (user) LoRAs --------------------------------------------------------
# Up to three additional LoRAs stacked after the Turbo LoRA (see
# workflow._model_branch). The files are NOT part of the Model Cache
# snapshot: at boot the worker fetches them itself
# (storage.download_extra_loras), so swapping LoRAs is an env change +
# worker restart, never a rebuild. EXTRA_LORA_KEY{,_2,_3} are object keys
# inside S3_BUCKET_DEFAULT; empty disables that slot.
# EXTRA_LORA_URL{,_2,_3} is the alternative source for a slot: the worker
# downloads the file straight from that URL at boot. It exists for LoRAs
# too large to push into the bucket through the storage web UI (B2's web
# uploader refuses files over 500 MB). A set URL wins over the slot's key.
EXTRA_LORA_KEY = os.getenv("EXTRA_LORA_KEY", "")
EXTRA_LORA_STRENGTH = float(os.getenv("EXTRA_LORA_STRENGTH", "0.5"))
EXTRA_LORA_KEY_2 = os.getenv("EXTRA_LORA_KEY_2", "")
EXTRA_LORA_STRENGTH_2 = float(os.getenv("EXTRA_LORA_STRENGTH_2", "0.5"))
EXTRA_LORA_KEY_3 = os.getenv("EXTRA_LORA_KEY_3", "")
EXTRA_LORA_STRENGTH_3 = float(os.getenv("EXTRA_LORA_STRENGTH_3", "0.5"))
EXTRA_LORAS = [
    (EXTRA_LORA_KEY, EXTRA_LORA_STRENGTH),
    (EXTRA_LORA_KEY_2, EXTRA_LORA_STRENGTH_2),
    (EXTRA_LORA_KEY_3, EXTRA_LORA_STRENGTH_3),
]
EXTRA_LORA_URL = os.getenv("EXTRA_LORA_URL", "")
EXTRA_LORA_URL_2 = os.getenv("EXTRA_LORA_URL_2", "")
EXTRA_LORA_URL_3 = os.getenv("EXTRA_LORA_URL_3", "")
EXTRA_LORA_URLS = [EXTRA_LORA_URL, EXTRA_LORA_URL_2, EXTRA_LORA_URL_3]

# -- Per-request dynamic LoRAs --------------------------------------------------
# A request may carry a `loras` list (see validator._normalize_loras):
# up to MAX_DYN_LORAS entries naming a file by bucket key and/or URL,
# each with its own strength. When the list is present and non-empty it
# REPLACES the env-wired slots above for that job — the caller's app
# picks the full extra-LoRA set per generation; when it is absent the
# env slots apply exactly as before. The handler fetches the files just
# before building the graph (storage.download_dyn_loras); downloads
# cache in models/loras/<DYN_LORA_SUBDIR>/ on the worker's disk, so a
# later job on the same worker reuses them, and the graph references
# them as "<DYN_LORA_SUBDIR>/<filename>". FL2VA (i2v) mode only: the
# r2v graph has no extra-LoRA chain, so there `loras` is ignored (the
# validator counts it into the job meta instead of erroring).
MAX_DYN_LORAS = 5
DYN_LORA_MAX_STRENGTH = 1.5
DYN_LORA_SUBDIR = "dyn_loras"

# -- Long-video chaining + frame interpolation --------------------------------
# A request may carry `long_segments` (see validator._normalize_long_segments):
# 2..LONG_CHAIN_MAX_SEGMENTS clips generated back to back in one job,
# each continuing the previous clip's tail latent (the
# ComfyUI-MiniMaxH3-PrefixStream nodes, self-fetched at boot — see
# src/node_packs.py), then stitched into ONE mp4. The total cap keeps
# the whole chain well inside the endpoint's execution timeout: every
# segment costs a full generation pass, chaining saves no time.
LONG_CHAIN_MAX_SEGMENTS = int(os.getenv("LONG_CHAIN_MAX_SEGMENTS", "6"))
LONG_CHAIN_MAX_TOTAL_SECONDS = int(os.getenv("LONG_CHAIN_MAX_TOTAL_SECONDS", "45"))
LONG_CHAIN_MIN_SEGMENT_SECONDS = 2
# Protected overlap copied from the previous segment's tail, on the
# model's 17k+5 frame grid (workflow.CONTEXT_FRAME_GRID); 39 is the
# node pack's own default (1.625 s of context). The workflow steps it
# down automatically when a segment is too short to hold it.
LONG_CHAIN_CONTEXT_FRAMES = int(os.getenv("LONG_CHAIN_CONTEXT_FRAMES", "39"))
# "native" = Native Masked AV, the pack's recommended path (needs a
# ComfyUI build with native MiniMax H3 AV-mask support); "safe" =
# the pack's Safe Native fallback. Deploy-time escape hatch, like
# SPEED_LORA — flip it without a rebuild if the native path errors.
LONG_CHAIN_CACHE_MODE = os.getenv("LONG_CHAIN_CACHE_MODE", "native").strip().lower()
if LONG_CHAIN_CACHE_MODE not in ("native", "safe"):
    raise ValueError(
        f"LONG_CHAIN_CACHE_MODE must be 'native' or 'safe', got {LONG_CHAIN_CACHE_MODE!r}"
    )

# Per-request `interpolate: true` doubles the frame rate (24 -> 48)
# with RIFE (ComfyUI-Frame-Interpolation, self-fetched at boot — see
# src/node_packs.py) inserted just before the video mux. Worker-level
# default is off; INTERPOLATE=1 flips the deploy-time default, and
# the request field overrides it per job either way.
INTERPOLATE_DEFAULT = _env_bool("INTERPOLATE", "0")
RIFE_CKPT_NAME = os.getenv("RIFE_CKPT_NAME", "rife49.pth")
