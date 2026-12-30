"""Input validation for the MiniMax-H3 ComfyUI worker.

Field-for-field mirror of the earlier diffusers worker's validator so
existing clients and API.md keep working unchanged. The only behavioral
difference: frame-count snapping is delegated to
workflow.frame_length() here rather than reimplemented, since that module
already has to reproduce the same `17n + 5` grid math for the ComfyUI node
graph and the two must never drift apart.
"""

import re

from src import config
from src.errors import ValidationError
from src.workflow import frame_length, obvpm_raw_frames


def _validate_image_source(inp: dict, url_key: str, b64_key: str) -> bool:
    has_url = bool(inp.get(url_key))
    has_b64 = bool(inp.get(b64_key))
    if has_url and has_b64:
        raise ValidationError(
            f"Provide either {url_key} or {b64_key}, not both.",
            hint="Remove one of the image source fields.",
        )
    return has_url or has_b64


def _normalize_ref_images(raw) -> list[dict]:
    """ref_images -> [{"url": ...} | {"base64": ...}, ...], prompt order.

    Each entry may be an object with exactly one of `url` / `base64`, or a
    bare string: http(s) URLs are taken as `url`, anything else (raw base64
    or a data: URL) as `base64`."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValidationError(
            "ref_images must be an array.",
            hint='e.g. [{"url": "https://..."}, {"base64": "..."}]',
        )
    if len(raw) > config.MAX_REF_IMAGES:
        raise ValidationError(
            f"ref_images accepts at most {config.MAX_REF_IMAGES} images.",
            hint=f"You sent {len(raw)}.",
        )
    refs = []
    for i, item in enumerate(raw):
        if isinstance(item, str) and item:
            if item.startswith(("http://", "https://")):
                refs.append({"url": item})
            else:
                refs.append({"base64": item})
            continue
        if isinstance(item, dict):
            url, b64 = item.get("url"), item.get("base64")
            if bool(url) != bool(b64) and isinstance(url or b64, str):
                refs.append({"url": url} if url else {"base64": b64})
                continue
        raise ValidationError(
            f"ref_images[{i}] must be a URL/base64 string or an object with exactly one of 'url' or 'base64'.",
        )
    return refs


def _normalize_ref_videos(raw) -> list[dict]:
    """ref_videos -> [{"url": ...} | {"base64": ...}, ...], prompt order.

    Same entry shapes as ref_images. Reference videos are the R2V
    endpoint's way to redo a clip's audio/dialogue: the video's frames
    condition MiniMaxH3ReferenceToVideo as <Video N> (2-15 s at 24 fps
    per the node's own spec)."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValidationError(
            "ref_videos must be an array.",
            hint='e.g. [{"url": "https://..."}, {"base64": "..."}]',
        )
    if len(raw) > config.MAX_REF_VIDEOS:
        raise ValidationError(
            f"ref_videos accepts at most {config.MAX_REF_VIDEOS} videos.",
            hint=f"You sent {len(raw)}.",
        )
    refs = []
    for i, item in enumerate(raw):
        if isinstance(item, str) and item:
            if item.startswith(("http://", "https://")):
                refs.append({"url": item})
            else:
                refs.append({"base64": item})
            continue
        if isinstance(item, dict):
            url, b64 = item.get("url"), item.get("base64")
            if bool(url) != bool(b64) and isinstance(url or b64, str):
                refs.append({"url": url} if url else {"base64": b64})
                continue
        raise ValidationError(
            f"ref_videos[{i}] must be a URL/base64 string or an object with exactly one of 'url' or 'base64'.",
        )
    return refs


def _normalize_loras(raw) -> list[dict]:
    """loras -> [{"key": ...|None, "url": ...|None, "strength": float}, ...].

    Per-request dynamic LoRAs (both modes — the handler chains them in
    r2v mode, where this function is not called; see validate_input).
    Each entry names a LoRA file by bucket `key` and/or download `url`
    (a set URL wins at fetch time, mirroring the env slots' rule) and
    may carry its own `strength` (0-1.5, default 1.0). When the list is
    present and non-empty it replaces the env-wired EXTRA_LORA slots
    for the job; absent/empty keeps the env behavior exactly."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValidationError(
            "loras must be an array.",
            hint='e.g. [{"key": "my_lora.safetensors", "strength": 0.8}]',
        )
    if len(raw) > config.MAX_DYN_LORAS:
        raise ValidationError(
            f"loras accepts at most {config.MAX_DYN_LORAS} entries.",
            hint=f"You sent {len(raw)}.",
        )
    out = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValidationError(
                f"loras[{i}] must be an object with a 'key' and/or 'url'.",
                hint='e.g. {"key": "my_lora.safetensors", "strength": 0.8}',
            )
        key = item.get("key")
        url = item.get("url")
        if key is not None and not isinstance(key, str):
            raise ValidationError(f"loras[{i}].key must be a string.")
        if url is not None and not isinstance(url, str):
            raise ValidationError(f"loras[{i}].url must be a string.")
        key = (key or "").strip() or None
        url = (url or "").strip() or None
        if key is None and url is None:
            raise ValidationError(
                f"loras[{i}] must have a 'key' or a 'url'.",
                hint="Name the LoRA file by bucket key, download URL, or both.",
            )
        if key is not None and not key.rsplit("/", 1)[-1]:
            raise ValidationError(
                f"loras[{i}].key must end with a filename.",
                hint=f"You sent key={key!r}.",
            )
        strength = item.get("strength", 1.0)
        if not isinstance(strength, (int, float)) or isinstance(strength, bool) \
                or strength < 0 or strength > config.DYN_LORA_MAX_STRENGTH:
            raise ValidationError(
                f"loras[{i}].strength must be a number between 0 and {config.DYN_LORA_MAX_STRENGTH}.",
                hint=f"You sent strength={strength!r}.",
            )
        out.append({"key": key, "url": url, "strength": float(strength)})
    return out


def _normalize_long_segments(raw) -> list[dict]:
    """long_segments -> [{"seconds": int, "prompt": str}, ...].

    Long-video chaining (FL2VA only — the handler ignores the field
    in r2v mode, where this function is not called; see
    validate_input). 2..config.LONG_CHAIN_MAX_SEGMENTS segments, each
    LONG_CHAIN_MIN_SEGMENT_SECONDS..MAX_SECONDS with its own prompt,
    the total capped at LONG_CHAIN_MAX_TOTAL_SECONDS. Absent/None
    returns [] and the job is an ordinary single generation."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValidationError(
            "long_segments must be an array.",
            hint='e.g. [{"seconds": 8, "prompt": "..."}, {"seconds": 8, "prompt": "..."}]',
        )
    if len(raw) < 2:
        raise ValidationError(
            "long_segments must contain at least 2 segments.",
            hint="For a single clip, omit long_segments and use the plain prompt/seconds fields.",
        )
    if len(raw) > config.LONG_CHAIN_MAX_SEGMENTS:
        raise ValidationError(
            f"long_segments accepts at most {config.LONG_CHAIN_MAX_SEGMENTS} segments.",
            hint=f"You sent {len(raw)}.",
        )
    out = []
    total = 0
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValidationError(
                f"long_segments[{i}] must be an object with 'seconds' and 'prompt'.",
                hint='e.g. {"seconds": 8, "prompt": "..."}',
            )
        seconds = item.get("seconds")
        if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) \
                or seconds != int(seconds):
            raise ValidationError(
                f"long_segments[{i}].seconds must be an integer.",
                hint=f"Allowed range: {config.LONG_CHAIN_MIN_SEGMENT_SECONDS}-{config.MAX_SECONDS}",
            )
        seconds = int(seconds)
        if seconds < config.LONG_CHAIN_MIN_SEGMENT_SECONDS or seconds > config.MAX_SECONDS:
            raise ValidationError(
                f"long_segments[{i}].seconds must be between "
                f"{config.LONG_CHAIN_MIN_SEGMENT_SECONDS} and {config.MAX_SECONDS}.",
                hint=f"You sent seconds={seconds}.",
            )
        seg_prompt = item.get("prompt")
        if not isinstance(seg_prompt, str) or not seg_prompt.strip():
            raise ValidationError(f"long_segments[{i}].prompt is required.")
        seg_prompt = seg_prompt.strip()
        if len(seg_prompt) > config.MAX_PROMPT_LENGTH:
            raise ValidationError(
                f"long_segments[{i}].prompt exceeds max length ({config.MAX_PROMPT_LENGTH} chars).",
                hint="Shorten the segment prompt.",
            )
        total += seconds
        out.append({"seconds": seconds, "prompt": seg_prompt})
    if total > config.LONG_CHAIN_MAX_TOTAL_SECONDS:
        raise ValidationError(
            f"long_segments total duration must be at most "
            f"{config.LONG_CHAIN_MAX_TOTAL_SECONDS} seconds.",
            hint=f"Your segments add up to {total} seconds.",
        )
    return out


_OBVPM_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


def _obvpm_pair(raw, field: str, require_cond: bool = False) -> dict:
    if not isinstance(raw, dict):
        raise ValidationError(
            f"obvpm.{field} must be an object with video_url and mctx_url.")
    video_url = raw.get("video_url")
    mctx_url = raw.get("mctx_url")
    for name, value in (("video_url", video_url), ("mctx_url", mctx_url)):
        if not isinstance(value, str) or not value.startswith(
                ("http://", "https://")):
            raise ValidationError(
                f"obvpm.{field}.{name} must be an http(s) URL.")
    out = {"video_url": video_url, "mctx_url": mctx_url}
    cond_url = raw.get("cond_url")
    if cond_url is not None:
        if not isinstance(cond_url, str) or not cond_url.startswith(
                ("http://", "https://")):
            raise ValidationError(
                f"obvpm.{field}.cond_url must be an http(s) URL.")
        out["cond_url"] = cond_url
    elif require_cond:
        # The joint refine samples each clip under its saved
        # conditioning; without the .cond there is nothing to
        # condition on and the pack refuses the clip by name.
        # Takes generated before conditioning was saved cannot
        # be upscaled — fail here, before any GPU time is spent.
        raise ValidationError(
            f"obvpm.{field}.cond_url is required for upscale.",
            hint="This take has no saved conditioning (.cond); "
                 "only takes generated with conditioning saved "
                 "can be upscaled/refined.")
    return out


def _normalize_obvpm(raw) -> dict | None:
    """obvpm -> normalized minimal-mode job, or None for a plain job.

    Actions: root (first segment), extend (parent pair), bridge
    (left+right pairs, redo a middle segment), assemble (sequence
    of pairs -> one MP4), upscale (sequence of triplets ->
    latent-upscaled, jointly refined MP4). Take pairs are the
    exact MP4 + .mctx.safetensors URLs a previous OBVPM job
    returned; upscale triplets add the take's .cond URL."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValidationError("obvpm must be a JSON object.")
    action = raw.get("action")
    if action not in ("root", "extend", "bridge", "assemble",
                      "upscale"):
        raise ValidationError(
            "obvpm.action must be root, extend, bridge, assemble "
            "or upscale.",
            hint=f"You sent action={action!r}.")
    project_id = raw.get("project_id") or "project"
    take_id = raw.get("take_id") or "take"
    for name, value in (("project_id", project_id), ("take_id", take_id)):
        if not isinstance(value, str) or not _OBVPM_ID_RE.match(value):
            raise ValidationError(
                f"obvpm.{name} must be 1-80 letters, digits, '-' or '_'.")
    pin_window = raw.get("pin_window", config.OBVPM_PIN_WINDOW)
    if pin_window != config.OBVPM_PIN_WINDOW:
        raise ValidationError(
            f"obvpm.pin_window must be {config.OBVPM_PIN_WINDOW} "
            "in minimal mode.",
            hint="Masked pins are only legal on the shared AV grid.")
    out = {
        "action": action,
        "project_id": project_id,
        "take_id": take_id,
        "pin_window": pin_window,
        "parent": None,
        "left": None,
        "right": None,
        "sequence": [],
        "target_megapixels": config.OBVPM_UPSCALE_MEGAPIXELS,
        "refine_amount": 0.2,
    }
    if action == "extend":
        out["parent"] = _obvpm_pair(raw.get("parent"), "parent")
    elif action == "bridge":
        out["left"] = _obvpm_pair(raw.get("left"), "left")
        out["right"] = _obvpm_pair(raw.get("right"), "right")
    elif action in ("assemble", "upscale"):
        sequence = raw.get("sequence")
        # Assemble needs at least 2 takes to join; upscale can
        # refine a single segment's work too.
        min_takes = 2 if action == "assemble" else 1
        if not isinstance(sequence, list) or \
                len(sequence) < min_takes:
            raise ValidationError(
                f"obvpm.sequence must contain at least "
                f"{min_takes} take(s).")
        if len(sequence) > config.OBVPM_MAX_SEQUENCE:
            raise ValidationError(
                f"obvpm.sequence accepts at most "
                f"{config.OBVPM_MAX_SEQUENCE} takes.",
                hint=f"You sent {len(sequence)}.")
        out["sequence"] = [
            _obvpm_pair(item, f"sequence[{i}]",
                        require_cond=action == "upscale")
            for i, item in enumerate(sequence)
        ]
        if action == "upscale":
            megapixels = raw.get(
                "target_megapixels",
                config.OBVPM_UPSCALE_MEGAPIXELS)
            if not isinstance(megapixels, (int, float)) or \
                    not 0.25 <= float(megapixels) <= 4.0:
                raise ValidationError(
                    "obvpm.target_megapixels must be between "
                    "0.25 and 4.0.",
                    hint="2.0 turns 480p into roughly 1080p-class; "
                         "the upscaler can only enlarge, so a "
                         "target at or below the source size "
                         "fails in the worker.")
            out["target_megapixels"] = float(megapixels)
            refine = raw.get("refine_amount", 0.2)
            if not isinstance(refine, (int, float)) or \
                    not 0.05 <= float(refine) <= 0.5:
                raise ValidationError(
                    "obvpm.refine_amount must be between "
                    "0.05 and 0.5.",
                    hint="0.2 is the pack's working value; higher "
                         "redraws more detail but can change "
                         "faces and motion.")
            out["refine_amount"] = float(refine)
    return out


def validate_input(inp: dict) -> dict:
    """Validate and normalize job input. Returns a cleaned dict with defaults applied."""
    if not isinstance(inp, dict):
        raise ValidationError(
            "Input must be a JSON object.",
            hint="Send a JSON object with at least a 'prompt' field.",
        )

    has_first = _validate_image_source(inp, "image_url", "image_base64")
    has_last = _validate_image_source(inp, "last_image_url", "last_image_base64")
    is_i2v = has_first or has_last
    mode = "i2v" if is_i2v else "t2v"

    ref_images = _normalize_ref_images(inp.get("ref_images"))
    if config.WORKER_MODE == "r2v":
        if is_i2v:
            raise ValidationError(
                "This R2V endpoint does not take image_url/last_image_* keyframes.",
                hint="Pass the frame as one of ref_images and refer to it in the prompt as <Picture N>.",
            )
        mode = "r2v"
    elif ref_images:
        raise ValidationError(
            "ref_images requires the R2V endpoint.",
            hint="Send this request to the MiniMax-H3 R2V endpoint (WORKER_MODE=r2v).",
        )

    ref_videos = _normalize_ref_videos(inp.get("ref_videos"))
    if ref_videos and config.WORKER_MODE != "r2v":
        raise ValidationError(
            "ref_videos requires the R2V endpoint.",
            hint="Send this request to the MiniMax-H3 R2V endpoint (WORKER_MODE=r2v).",
        )

    # Per-request dynamic LoRAs. Both graphs chain them after
    # the speed LoRA (the ref2va branch of _model_branch takes
    # the same extra_loras list since 2026-12-05), so both
    # modes validate them the same way.
    dyn_loras = _normalize_loras(inp.get("loras"))
    loras_ignored = 0

    # Long-video chaining + frame interpolation. Both modes
    # validate them (r2v chaining added 2026-12-16: the
    # PrefixStream Applier sits between the R2V node and the
    # sampler the same way as FL2VA).
    long_segments = _normalize_long_segments(inp.get("long_segments"))
    long_segments_ignored = 0
    interpolate = inp.get("interpolate", config.INTERPOLATE_DEFAULT)
    if not isinstance(interpolate, bool):
        raise ValidationError("interpolate must be a boolean.")
    interpolate_ignored = False

    obvpm = _normalize_obvpm(inp.get("obvpm"))
    if obvpm is not None:
        if config.WORKER_MODE != "r2v" or not config.OBVPM_ENABLED:
            raise ValidationError(
                "obvpm requires the dedicated OBVPM endpoint.",
                hint="WORKER_MODE=r2v, SPEED_LORA=flex, OBVPM_ENABLED=1.")
        if ref_videos:
            raise ValidationError(
                "obvpm minimal mode does not take ref_videos.",
                hint="Continuity comes from the take sidecar, "
                     "identity from ref_images.")
        if long_segments or interpolate:
            raise ValidationError(
                "obvpm cannot combine with long_segments/interpolate.",
                hint="OBVPM segments are generated one take at a time.")

    prompt = inp.get("prompt", "")
    if not isinstance(prompt, str):
        raise ValidationError("prompt must be a string.")
    prompt = prompt.strip()
    if not prompt and obvpm is not None and \
            obvpm["action"] in ("assemble", "upscale"):
        prompt = obvpm["action"]
    if not prompt:
        raise ValidationError(
            "prompt is required.",
            hint="Provide a text description of the desired video.",
        )
    if len(prompt) > config.MAX_PROMPT_LENGTH:
        raise ValidationError(
            f"prompt exceeds max length ({config.MAX_PROMPT_LENGTH} chars).",
            hint="Shorten your prompt.",
        )

    # Validated for parity with the other workers, then ignored: the
    # checkpoint is guidance-distilled and has no negative prompt.
    negative_prompt = inp.get("negative_prompt", "")
    if not isinstance(negative_prompt, str):
        raise ValidationError("negative_prompt must be a string.")
    if len(negative_prompt) > config.MAX_PROMPT_LENGTH:
        raise ValidationError(
            f"negative_prompt exceeds max length ({config.MAX_PROMPT_LENGTH} chars).",
        )

    seconds = inp.get("seconds", config.DEFAULT_SECONDS)
    if not isinstance(seconds, (int, float)) or seconds != int(seconds):
        raise ValidationError(
            "seconds must be an integer.",
            hint=f"Allowed range: {config.MIN_SECONDS}-{config.MAX_SECONDS}",
        )
    seconds = int(seconds)
    if seconds < config.MIN_SECONDS or seconds > config.MAX_SECONDS:
        raise ValidationError(
            f"seconds must be between {config.MIN_SECONDS} and {config.MAX_SECONDS}.",
            hint=(
                f"You sent seconds={seconds}. This endpoint accepts "
                f"{config.MIN_SECONDS}-{config.MAX_SECONDS} (env MIN_SECONDS / MAX_SECONDS); "
                f"MiniMax-H3 is trained on {config.TRAINED_MIN_SECONDS}-{config.SECONDS_CEILING} second clips."
            ),
        )

    fps = inp.get("fps", config.DEFAULT_FPS)
    if fps not in config.ALLOWED_FPS:
        raise ValidationError(
            f"fps must be one of {sorted(config.ALLOWED_FPS)}.",
            hint=f"You sent fps={fps}. MiniMax-H3 generates at a fixed 24 fps.",
        )

    num_frames = frame_length(seconds, fps)
    if obvpm is not None and \
            obvpm["action"] not in ("assemble", "upscale"):
        pin_count = {"root": 0, "extend": 1, "bridge": 2}[obvpm["action"]]
        raw_frames = obvpm_raw_frames(
            seconds, pin_count, obvpm["pin_window"])
        if raw_frames > 362:
            raise ValidationError(
                "obvpm segment is too long with its pinned context.",
                hint="Shorten seconds; raw length must stay within "
                     "the model's 362-frame ceiling.")

    turbo = None
    ref_image_size = "match"
    scheduler = "simple"
    if mode == "r2v":
        turbo = inp.get("turbo", config.R2V_TURBO_DEFAULT)
        if not isinstance(turbo, bool):
            raise ValidationError("turbo must be a boolean.")
        ref_image_size = inp.get("ref_image_size", ref_image_size)
        if ref_image_size not in config.REF_IMAGE_SIZES:
            raise ValidationError(
                f"ref_image_size must be one of {list(config.REF_IMAGE_SIZES)}.",
                hint="'max' keeps more reference detail but can be several times slower.",
            )
        scheduler = inp.get("scheduler", scheduler)
        if scheduler not in config.R2V_SCHEDULERS:
            raise ValidationError(f"scheduler must be one of {list(config.R2V_SCHEDULERS)}.")

    # R2V has no single default: None lets workflow.build_r2v_workflow pick
    # 8 (turbo) or 20 (base) to match whichever branch the request chose.
    default_steps = None if mode == "r2v" else config.DEFAULT_STEPS
    steps = inp.get("steps", default_steps)
    if steps is not None and (not isinstance(steps, int) or steps < 1 or steps > config.MAX_STEPS):
        raise ValidationError(
            f"steps must be an integer between 1 and {config.MAX_STEPS}.",
            hint=f"You sent steps={steps}.",
        )

    cfg_scale = inp.get("cfg_scale", config.DEFAULT_CFG_SCALE)
    if not isinstance(cfg_scale, (int, float)) or cfg_scale < 0 or cfg_scale > 20:
        raise ValidationError(
            "cfg_scale must be a number between 0 and 20.",
            hint=f"You sent cfg_scale={cfg_scale}.",
        )

    seed = inp.get("seed", config.DEFAULT_SEED)
    if not isinstance(seed, int):
        raise ValidationError("seed must be an integer.")

    resolution = inp.get("resolution")
    if resolution:
        if resolution not in config.RESOLUTION_PRESETS:
            presets = ", ".join(sorted(config.RESOLUTION_PRESETS.keys()))
            raise ValidationError(
                f"Unknown resolution preset: {resolution}",
                hint=f"Available presets: {presets}. Or specify width/height directly.",
            )
        width, height = config.RESOLUTION_PRESETS[resolution]
    else:
        width = inp.get("width", config.DEFAULT_WIDTH)
        height = inp.get("height", config.DEFAULT_HEIGHT)

    if not isinstance(width, int) or not isinstance(height, int):
        raise ValidationError("width and height must be integers.")
    if width < config.MIN_DIMENSION or height < config.MIN_DIMENSION:
        raise ValidationError(
            f"width and height must be at least {config.MIN_DIMENSION}.",
            hint=f"You sent {width}x{height}.",
        )
    if width % config.MOD_VALUE != 0 or height % config.MOD_VALUE != 0:
        snapped_w = width // config.MOD_VALUE * config.MOD_VALUE
        snapped_h = height // config.MOD_VALUE * config.MOD_VALUE
        raise ValidationError(
            f"width and height must be divisible by {config.MOD_VALUE}.",
            hint=f"You sent {width}x{height}. Try {snapped_w}x{snapped_h}.",
        )
    if width * height > config.MAX_RESOLUTION_AREA:
        raise ValidationError(
            f"Total pixels ({width}x{height}={width*height}) exceeds max ({config.MAX_RESOLUTION_AREA}).",
            hint="Use a smaller resolution or increase MAX_RESOLUTION_AREA.",
        )

    # Accepted, ignored: MiniMax-H3's keyframes have no strength knob.
    image_strength = float(inp.get("image_strength", 1.0))
    if image_strength < 0 or image_strength > 1.0:
        raise ValidationError(
            "image_strength must be between 0 and 1.",
            hint=f"You sent image_strength={image_strength}.",
        )

    mute = inp.get("mute", False)
    if not isinstance(mute, bool):
        raise ValidationError("mute must be a boolean.")

    # Extra LoRA strengths. The LoRA files themselves are deploy-time
    # choices (config.EXTRA_LORA_KEY{,_2,_3}); per request only their
    # strengths are tunable, with 0 disabling that slot for the job.
    def _strength(field: str, default: float) -> float:
        v = inp.get(field, default)
        if not isinstance(v, (int, float)) or isinstance(v, bool) \
                or v < 0 or v > 2:
            raise ValidationError(
                f"{field} must be a number between 0 and 2.",
                hint=f"You sent {field}={v!r}.",
            )
        return float(v)

    lora_strength = _strength("lora_strength", config.EXTRA_LORA_STRENGTH)
    lora_strength_2 = _strength("lora_strength_2", config.EXTRA_LORA_STRENGTH_2)
    lora_strength_3 = _strength("lora_strength_3", config.EXTRA_LORA_STRENGTH_3)

    video_vae = inp.get("video_vae", config.VIDEO_VAE_DEFAULT)
    if video_vae not in config.VIDEO_VAES:
        raise ValidationError(
            f"video_vae must be one of {list(config.VIDEO_VAES)}.",
            hint=f"You sent video_vae={video_vae!r}.",
        )

    attention = inp.get("attention", config.ATTENTION_DEFAULT)
    if attention not in config.ATTENTION_BACKENDS:
        raise ValidationError(
            f"attention must be one of {list(config.ATTENTION_BACKENDS)}.",
            hint=f"You sent attention={attention!r}.",
        )

    output_cfg = inp.get("output", {})
    if not isinstance(output_cfg, dict):
        raise ValidationError("output must be a JSON object.")

    ignored = [p for p in config.IGNORED_PARAMS if p in inp]
    if mode != "r2v":
        ignored += [p for p in config.R2V_ONLY_PARAMS if p in inp]

    return {
        "mode": mode,
        "image_url": inp.get("image_url"),
        "image_base64": inp.get("image_base64"),
        "last_image_url": inp.get("last_image_url"),
        "last_image_base64": inp.get("last_image_base64"),
        "ref_images": ref_images,
        "ref_videos": ref_videos,
        "turbo": turbo,
        "ref_image_size": ref_image_size,
        "scheduler": scheduler,
        "image_strength": image_strength,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "seconds": seconds,
        "fps": fps,
        "num_frames": num_frames,
        "steps": steps,
        "cfg_scale": float(cfg_scale),
        "seed": seed,
        "width": width,
        "height": height,
        "mute": mute,
        "lora_strength": float(lora_strength),
        "lora_strength_2": float(lora_strength_2),
        "lora_strength_3": float(lora_strength_3),
        "loras": dyn_loras,
        "loras_ignored": loras_ignored,
        "long_segments": long_segments,
        "long_segments_ignored": long_segments_ignored,
        "interpolate": interpolate,
        "interpolate_ignored": interpolate_ignored,
        "obvpm": obvpm,
        "attention": attention,
        "video_vae": video_vae,
        "ignored_params": ignored,
        "output": {
            "bucket": output_cfg.get("bucket", config.S3_BUCKET_DEFAULT),
            "prefix": output_cfg.get("prefix", "minimax-h3-comfy/"),
            "public": output_cfg.get("public", True),
            "ttl_seconds": output_cfg.get("ttl_seconds", 0),
        },
    }
