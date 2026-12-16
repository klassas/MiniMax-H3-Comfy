"""RunPod Serverless handler for the MiniMax-H3 ComfyUI worker.

Unlike the diffusers sibling, this worker does not load model weights into
its own process. It launches ComfyUI as a subprocess and talks to it over
HTTP/WebSocket (src/comfy_client.py); ComfyUI resolves and loads weights
lazily, per node, the first time a prompt graph references them. What this
handler owns is the RunPod job contract: validating input (src/validator.py,
same field set as the diffusers sibling's API.md), fetching keyframes
(src/image.py), building the node graph (src/workflow.py), running it, and
uploading the resulting mp4 (src/storage.py) — no video encoding of its own,
ComfyUI's CreateVideo/SaveVideo nodes already produce a muxed mp4.

Mode is implicit, same as the sibling: image_url/image_base64/last_image_*
present -> I2V (fl2va); otherwise -> T2V (t2va). A WORKER_MODE=r2v
deployment serves Reference-to-Video (ref2va) instead: every job takes up
to 9 `ref_images` and no keyframes.
"""

import io
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback

import runpod

from src import config, watchdog
from src.comfy_client import ComfyClient, ComfyError, new_client_id
from src.errors import InferenceError, ValidationError, format_error
from src.image import fetch_image, fetch_last_image, fetch_ref_images, fetch_ref_videos, preprocess_image
from src.model_link import ModelLinkError, link_model_cache
from src.node_packs import PACK_FRAME_INTERPOLATION, PACK_PREFIX_STREAM, ensure_node_packs
from src.storage import download_dyn_loras, download_extra_loras, download_speed_lora, upload_video
from src.validator import validate_input
from src.workflow import (
    OUTPUT_NODE_ID, VAE_VIDEO_FILES, add_interpolation, build_chain_segment_workflow,
    build_r2v_workflow, build_stitch_workflow, build_workflow, context_frames_for,
    frame_length,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(filename)-20s:%(lineno)-4d %(asctime)s %(message)s",
)
logger = logging.getLogger("minimax-h3-comfy")

_COMFY_READY = threading.Event()
_COMFY_ERROR: Exception | None = None
_comfy_process: subprocess.Popen | None = None
_client = ComfyClient(host=config.COMFY_HOST, port=config.COMFY_PORT)
_EXTRA_LORA_NAMES: list = [None, None, None]
# Node-pack availability from the boot-time self-fetch
# (src/node_packs.py): {pack name: bool}. Empty until boot runs;
# chain/interpolation jobs check it and fail with a clear error
# when their pack is missing instead of dying inside ComfyUI.
_NODE_PACKS: dict = {}


# -- ComfyUI subprocess boot ───────────────────────────────────────────────────

def _boot_comfy_bg() -> None:
    """Symlink the Model Cache snapshot into ComfyUI's models/ tree, launch
    ComfyUI, and wait for its HTTP server to answer. Runs on a background
    thread so request validation can overlap the boot, same pattern as the
    diffusers sibling's background model load."""
    global _COMFY_ERROR, _comfy_process, _EXTRA_LORA_NAMES, _NODE_PACKS
    try:
        logger.info("Linking Model Cache snapshot into ComfyUI models/...")
        snapshot_root = link_model_cache(os.path.join(config.COMFY_DIR, "models"))
        logger.info("Model weights linked from %s", snapshot_root)

        _EXTRA_LORA_NAMES = download_extra_loras(
            os.path.join(config.COMFY_DIR, "models", "loras")
        )
        for _name, (_key, _default) in zip(_EXTRA_LORA_NAMES, config.EXTRA_LORAS):
            if _name:
                logger.info(
                    "Extra LoRA enabled: %s (default strength %.2f)",
                    _name, _default,
                )

        speed_lora_name = download_speed_lora(
            os.path.join(config.COMFY_DIR, "models", "loras")
        )
        if speed_lora_name:
            logger.info("Speed LoRA (Pika H3 Flex) enabled: %s", speed_lora_name)

        # Custom-node packs for long-video chaining / interpolation.
        # Fetched BEFORE ComfyUI starts so its custom_nodes scan sees
        # them. A failed fetch never blocks boot (legacy jobs do not
        # need the packs); _run_job checks _NODE_PACKS per job.
        _NODE_PACKS = ensure_node_packs(
            os.path.join(config.COMFY_DIR, "custom_nodes")
        )
        for _pack, _ok in _NODE_PACKS.items():
            logger.info(
                "Node pack %s: %s", _pack,
                "ready" if _ok else "UNAVAILABLE (jobs needing it will fail with a clear error)",
            )

        logger.info("Starting ComfyUI subprocess in %s", config.COMFY_DIR)
        comfy_args = [
            sys.executable, "main.py",
            "--listen", config.COMFY_HOST,
            "--port", str(config.COMFY_PORT),
        ]
        if config.COMFY_DISABLE_PINNED_MEMORY:
            comfy_args.append("--disable-pinned-memory")
        if config.COMFY_DISABLE_COMPILER:
            comfy_args.append("--disable-comfy-compiler")
        _comfy_process = subprocess.Popen(
            comfy_args,
            cwd=config.COMFY_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        threading.Thread(target=_pipe_comfy_logs, daemon=True).start()

        _client.wait_until_alive(config.COMFY_BOOT_TIMEOUT_S)
        logger.info("ComfyUI is up.")
    except (ModelLinkError, ComfyError) as e:
        _COMFY_ERROR = e
        logger.exception("ComfyUI boot failed")
    except BaseException as e:
        _COMFY_ERROR = e
        logger.exception("ComfyUI boot failed (unexpected)")
    finally:
        _COMFY_READY.set()


def _pipe_comfy_logs() -> None:
    """Forward the ComfyUI subprocess's own stdout/stderr into this worker's
    log stream — otherwise its cold-start progress and any node errors are
    invisible in RunPod's worker log."""
    if _comfy_process is None or _comfy_process.stdout is None:
        return
    for line in _comfy_process.stdout:
        logger.info("[comfyui] %s", line.rstrip())


def _wait_for_comfy() -> None:
    _COMFY_READY.wait()
    if _COMFY_ERROR is not None:
        raise InferenceError(f"ComfyUI failed to start: {_COMFY_ERROR}")
    if _comfy_process is not None and _comfy_process.poll() is not None:
        raise InferenceError(
            f"ComfyUI process exited early (code {_comfy_process.returncode})."
        )


# -- Keyframe upload ───────────────────────────────────────────────────────────

def _upload_keyframe(img, filename: str) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return _client.upload_image(buf.getvalue(), filename)


def _prepare_images(params, job_id: str):
    """Returns (first_name, last_name) — filenames already uploaded to
    ComfyUI's input/ directory, or None. Mirrors the diffusers sibling's
    _prepare_images canvas-alignment behavior: the first keyframe (or the
    last, if that's all there is) sets the canvas, the other is resized onto
    it — MiniMax-H3 stretches the first frame and cover-crops the last."""
    first = fetch_image(params)
    last = fetch_last_image(params)

    if first is None and last is None:
        return None, None

    anchor = first if first is not None else last
    anchor = preprocess_image(anchor, params["width"], params["height"], config.MOD_VALUE)
    width, height = anchor.size

    other = last if first is not None else None
    if other is not None:
        other = preprocess_image(other, width, height, config.MOD_VALUE)

    if first is not None:
        first_name = _upload_keyframe(anchor, f"{job_id}_first.png")
        last_name = _upload_keyframe(other, f"{job_id}_last.png") if other is not None else None
    else:
        first_name = None
        last_name = _upload_keyframe(anchor, f"{job_id}_last.png")

    return first_name, last_name


def _prepare_ref_images(params, job_id: str) -> list[str]:
    """Upload R2V references to ComfyUI's input/ dir, in prompt order.
    Uploaded at their own size — MiniMaxH3ReferenceToVideo rescales them
    itself according to ref_image_size, so no canvas alignment here."""
    return [
        _upload_keyframe(img, f"{job_id}_ref{i}.png")
        for i, img in enumerate(fetch_ref_images(params))
    ]


def _prepare_ref_videos(params, job_id: str) -> list[str]:
    """Upload R2V reference videos to ComfyUI's input/ dir, in prompt
    order — the i-th one is what the prompt calls <Video i+1>. Goes
    through the same /upload/image route as the keyframes: ComfyUI
    stores the bytes untouched under the given name, and LoadVideo
    picks the file up by that name (its extension is preserved)."""
    return [
        _client.upload_image(data, f"{job_id}_refvideo{i}{ext}")
        for i, (data, ext) in enumerate(fetch_ref_videos(params))
    ]


# -- Single job ────────────────────────────────────────────────────────────────

def _run_job(job_id: str, params: dict) -> dict:
    timings = {}
    is_r2v = params["mode"] == "r2v"

    # Fail before any GPU work if the Model Cache snapshot predates the
    # INT8 VAE: ComfyUI would only reject the graph after preprocessing.
    vae_file = VAE_VIDEO_FILES[params["video_vae"]]
    if not os.path.exists(os.path.join(config.COMFY_DIR, "models", "vae", vae_file)):
        raise ValidationError(
            f"video_vae={params['video_vae']!r} is not available on this worker ({vae_file} missing).",
            hint="The endpoint's Model Cache snapshot predates it; use video_vae='fp16' or refresh the cache.",
        )

    # Long-chain / interpolation jobs need their node packs (fetched
    # at boot, src/node_packs.py). Fail here, before any GPU work,
    # with the reason — not inside ComfyUI as an unknown-node error.
    if params["long_segments"] and not _NODE_PACKS.get(PACK_PREFIX_STREAM, False):
        raise InferenceError(
            "long_segments needs the ComfyUI-MiniMaxH3-PrefixStream node pack, "
            "which this worker could not fetch at boot.",
            hint="Check the worker log for the pack download error, then restart the worker.",
        )
    if params["interpolate"] and not _NODE_PACKS.get(PACK_FRAME_INTERPOLATION, False):
        raise InferenceError(
            "interpolate needs the ComfyUI-Frame-Interpolation node pack, "
            "which this worker could not fetch at boot.",
            hint="Check the worker log for the pack download error, then restart the worker.",
        )

    t0 = time.perf_counter()
    if is_r2v:
        ref_names = _prepare_ref_images(params, job_id)
        ref_video_names = _prepare_ref_videos(params, job_id)
    else:
        first_name, last_name = _prepare_images(params, job_id)
    timings["preprocess_s"] = round(time.perf_counter() - t0, 3)

    # Per-request dynamic LoRAs (both modes since 2026-12-05:
    # the r2v graph chains them after the speed LoRA too).
    # Files fetch into models/loras/dyn_loras/ and cache across
    # jobs on this worker. When present they REPLACE the
    # env-wired slots for this job — the caller's app picks the
    # full extra-LoRA set per generation; when absent the env
    # slots apply exactly as before (FL2VA only: r2v never had
    # env slots, so there the chain stays empty).
    dyn_lora_names: list = []
    if params["loras"]:
        t0 = time.perf_counter()
        dyn_lora_names = download_dyn_loras(
            params["loras"],
            os.path.join(config.COMFY_DIR, "models", "loras"),
        )
        timings["lora_fetch_s"] = round(time.perf_counter() - t0, 3)

    if dyn_lora_names:
        extra_loras = [
            (name, entry["strength"])
            for name, entry in zip(dyn_lora_names, params["loras"])
        ]
        meta_loras = [
            {"name": name, "strength": entry["strength"]}
            for name, entry in zip(dyn_lora_names, params["loras"])
        ]
    elif is_r2v:
        extra_loras = []
        meta_loras = []
    else:
        extra_loras = [
            (
                _EXTRA_LORA_NAMES[i] if params[f"lora_strength{'_' + str(i + 1) if i else ''}"] > 0 else None,
                params[f"lora_strength{'_' + str(i + 1) if i else ''}"],
            )
            for i in range(3)
        ]
        meta_loras = [
            {"name": _EXTRA_LORA_NAMES[i],
             "strength": params[f"lora_strength{'_' + str(i + 1) if i else ''}"] if _EXTRA_LORA_NAMES[i] else 0}
            for i in range(3)
        ]

    seed = params["seed"]
    if seed < 0:
        import random
        seed = random.randint(0, 2**32 - 1)

    common = dict(
        prompt=params["prompt"],
        width=params["width"],
        height=params["height"],
        seconds=params["seconds"],
        seed=seed,
        steps=params["steps"],
        mute=params["mute"],
        attention=config.ATTENTION_BACKENDS[params["attention"]],
        video_vae=params["video_vae"],
        filename_prefix=f"minimax_h3/{job_id}",
    )
    chain_info = None
    if is_r2v and params["long_segments"]:
        workflow = None  # r2v chain, run by _run_chain_job
    elif is_r2v:
        workflow = build_r2v_workflow(
            ref_image_names=ref_names,
            ref_video_names=ref_video_names,
            extra_loras=extra_loras,
            turbo=params["turbo"],
            speed_lora=(
                config.SPEED_LORA if params["turbo"] else "off"
            ),
            ref_image_size=params["ref_image_size"],
            scheduler=params["scheduler"],
            **common,
        )
    elif params["long_segments"]:
        workflow = None  # a chain of prompts, run by _run_chain_job below
    else:
        workflow = build_workflow(
            speed_lora=config.SPEED_LORA,
            first_frame_name=first_name,
            last_frame_name=last_name,
            extra_loras=extra_loras,
            **common,
        )
        if params["interpolate"]:
            workflow = add_interpolation(workflow, config.RIFE_CKPT_NAME)

    client_id = new_client_id()
    t0 = time.perf_counter()
    try:
        if workflow is None:
            video_bytes, chain_info = _run_chain_job(
                job_id, params, extra_loras, seed,
                first_name if not is_r2v else None,
                last_name if not is_r2v else None,
                client_id,
                ref_names=ref_names if is_r2v else None,
                ref_video_names=(
                    ref_video_names if is_r2v else None
                ),
            )
        else:
            prompt_id = _client.queue(workflow, client_id)
            _client.wait_for_completion(prompt_id, client_id, config.COMFY_INFERENCE_TIMEOUT_S)
            video_bytes = _client.fetch_output(prompt_id, OUTPUT_NODE_ID)
    except ComfyError as e:
        raise InferenceError(str(e))
    timings["inference_s"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(video_bytes)
        mp4_path = f.name
    try:
        out_cfg = params["output"]
        video_url = upload_video(
            local_path=mp4_path,
            job_id=job_id,
            bucket=out_cfg["bucket"],
            prefix=out_cfg["prefix"],
            public=out_cfg["public"],
            ttl_seconds=out_cfg["ttl_seconds"],
        )
    finally:
        try:
            os.remove(mp4_path)
        except OSError:
            pass
    timings["upload_s"] = round(time.perf_counter() - t0, 3)
    timings["total_s"] = round(sum(timings.values()), 3)

    # Effective output numbers: a chain's totals come from its
    # segments, and interpolation doubles the frame rate (RIFE emits
    # 2N-1 frames for N inputs, so the duration is unchanged).
    out_seconds = chain_info["total_seconds"] if chain_info else params["seconds"]
    out_frames = chain_info["frames"] if chain_info else params["num_frames"]
    if params["interpolate"]:
        out_frames = out_frames * 2 - 1
    out_fps = params["fps"] * 2 if params["interpolate"] else params["fps"]

    meta = {
        "mode": params["mode"],
        "seconds": out_seconds,
        "fps": out_fps,
        "frames": out_frames,
        "seed": seed,
        "steps": chain_info["steps"] if chain_info else _reported_steps(workflow),
        "cfg_scale": params["cfg_scale"],
        "width": params["width"],
        "height": params["height"],
        "model": config.model_tag(params["turbo"]),
        "has_audio": not params["mute"],
        "audio_sampling_rate": None if params["mute"] else 32000,
        "attention": params["attention"],
        "video_vae": params["video_vae"],
        "loras": meta_loras,
        "ignored_params": params["ignored_params"],
    }
    if is_r2v:
        meta.update(
            ref_count=len(ref_names),
            ref_video_count=len(ref_video_names),
            turbo=params["turbo"],
            ref_image_size=params["ref_image_size"],
            scheduler=params["scheduler"],
        )
        if params["loras_ignored"]:
            # The r2v graph has no extra-LoRA chain; say so in the
            # meta instead of silently dropping the caller's LoRAs.
            meta["loras_ignored"] = params["loras_ignored"]
        if params["long_segments_ignored"]:
            # Same for chaining: the r2v graph has no continuation
            # path, so the field was ignored, noted here.
            meta["long_segments_ignored"] = params["long_segments_ignored"]
        if params["interpolate_ignored"]:
            meta["interpolate_ignored"] = True
    if chain_info:
        meta["long_chain"] = {
            "segments": len(params["long_segments"]),
            "total_seconds": chain_info["total_seconds"],
            "context_frames": chain_info["context_frames"],
        }
    if params["interpolate"]:
        meta["interpolate"] = True

    return {
        "status": "completed",
        "video_url": video_url,
        "meta": meta,
        "timing": timings,
    }


def _run_chain_job(
    job_id, params, extra_loras, seed, first_name, last_name,
    client_id, ref_names=None, ref_video_names=None,
):
    """Run a long-video chain: one segment prompt per long_segments
    entry, then one stitch prompt. Returns (video_bytes, info).

    Segment i>0 continues segment i-1's sampler latent, carried
    through MiniMaxSaveLatent/MiniMaxLoadLatent files under
    minimax_h3/<job_id>_chain (clip_index is 1-based there: segment
    j saves at j+1, segment i loads at i). Keyframes apply to the
    first segment only — the Applier drops native keyframes inside
    the protected head of a continuation. Each segment's mp4 is
    fetched and re-uploaded into ComfyUI's input/ dir so the stitch
    graph's LoadVideo can read it (the same route reference videos
    take). Interpolation, when requested, is applied once, on the
    stitched video."""
    segments = params["long_segments"]
    latent_prefix = f"minimax_h3/{job_id}_chain"
    steps = params["steps"] if params["steps"] is not None else config.DEFAULT_STEPS

    protected = [0]
    for seg in segments[1:]:
        ctx = context_frames_for(
            frame_length(seg["seconds"], params["fps"]),
            config.LONG_CHAIN_CONTEXT_FRAMES,
        )
        if ctx <= 0:
            raise InferenceError(
                f"A {seg['seconds']}s segment is too short to continue into.",
                hint="Make every segment after the first at least 2 seconds.",
            )
        protected.append(ctx)

    segment_names = []
    for i, seg in enumerate(segments):
        if ref_names is not None:
            graph = build_r2v_workflow(
                prompt=seg["prompt"],
                width=params["width"],
                height=params["height"],
                seconds=seg["seconds"],
                seed=seed + i,
                ref_image_names=ref_names,
                ref_video_names=ref_video_names,
                extra_loras=extra_loras,
                turbo=params["turbo"],
                speed_lora=(
                    config.SPEED_LORA if params["turbo"] else "off"
                ),
                steps=params["steps"],
                ref_image_size=params["ref_image_size"],
                scheduler=params["scheduler"],
                mute=params["mute"],
                filename_prefix=f"minimax_h3/{job_id}_seg{i}",
                attention=config.ATTENTION_BACKENDS[
                    params["attention"]
                ],
                video_vae=params["video_vae"],
                context_latent_prefix=(
                    latent_prefix if i > 0 else None
                ),
                context_clip_index=i,
                protected_frames=protected[i],
                cache_mode=config.LONG_CHAIN_CACHE_MODE,
                save_latent_prefix=(
                    latent_prefix if i < len(segments) - 1 else None
                ),
                save_latent_index=i + 1,
            )
            prompt_id = _client.queue(graph, client_id)
            _client.wait_for_completion(
                prompt_id, client_id,
                config.COMFY_INFERENCE_TIMEOUT_S,
            )
            seg_bytes = _client.fetch_output(
                prompt_id, OUTPUT_NODE_ID,
            )
            segment_names.append(
                _client.upload_image(
                    seg_bytes, f"{job_id}_seg{i}.mp4",
                ),
            )
            continue
        graph = build_chain_segment_workflow(
            prompt=seg["prompt"],
            width=params["width"],
            height=params["height"],
            seconds=seg["seconds"],
            seed=seed + i,
            speed_lora=config.SPEED_LORA,
            steps=params["steps"],
            first_frame_name=first_name if i == 0 else None,
            last_frame_name=last_name if i == 0 else None,
            mute=params["mute"],
            filename_prefix=f"minimax_h3/{job_id}_seg{i}",
            attention=config.ATTENTION_BACKENDS[params["attention"]],
            video_vae=params["video_vae"],
            extra_loras=extra_loras,
            context_latent_prefix=latent_prefix if i > 0 else None,
            context_clip_index=i,
            protected_frames=protected[i],
            cache_mode=config.LONG_CHAIN_CACHE_MODE,
            save_latent_prefix=latent_prefix if i < len(segments) - 1 else None,
            save_latent_index=i + 1,
        )
        prompt_id = _client.queue(graph, client_id)
        _client.wait_for_completion(prompt_id, client_id, config.COMFY_INFERENCE_TIMEOUT_S)
        seg_bytes = _client.fetch_output(prompt_id, OUTPUT_NODE_ID)
        segment_names.append(_client.upload_image(seg_bytes, f"{job_id}_seg{i}.mp4"))

    stitch = build_stitch_workflow(
        segment_names,
        protected,
        filename_prefix=f"minimax_h3/{job_id}",
        mute=params["mute"],
    )
    if params["interpolate"]:
        stitch = add_interpolation(stitch, config.RIFE_CKPT_NAME)
    prompt_id = _client.queue(stitch, client_id)
    _client.wait_for_completion(prompt_id, client_id, config.COMFY_INFERENCE_TIMEOUT_S)
    video_bytes = _client.fetch_output(prompt_id, OUTPUT_NODE_ID)

    total_frames = sum(
        frame_length(seg["seconds"], params["fps"]) for seg in segments
    ) - sum(protected)
    info = {
        "steps": steps,
        "frames": total_frames,
        "total_seconds": sum(seg["seconds"] for seg in segments),
        "context_frames": protected,
    }
    return video_bytes, info


def _reported_steps(workflow: dict) -> int:
    """Step count for the job meta. BasicScheduler carries it as an
    input; the Flex branch's ManualSigmas node has no steps input —
    there the sigma list length minus one IS the step count."""
    inputs = workflow["scheduler"]["inputs"]
    if "steps" in inputs:
        return inputs["steps"]
    return len(inputs["sigmas"].split(",")) - 1


# -- Entry point ──────────────────────────────────────────────────────────────

def handler(job: dict) -> dict:
    """RunPod serverless handler.

    Single T2V:   {"input": {"prompt": "..."}}
    Single I2V:   {"input": {"image_url": "...", "prompt": "..."}}
    Single R2V:   {"input": {"ref_images": [{"url": "..."}], "prompt": "<Picture 1> ..."}}
                  (WORKER_MODE=r2v deployments only)
    Any job may add "loras": [{"key": "...", "strength": 0.8}, ...]
                  to chain per-request LoRAs instead of the env-wired
                  slots (fetched from the bucket / URL at job time;
                  ignored on R2V deployments, noted in the job meta).
    Long video:   {"input": {"prompt": "...", "long_segments":
                  [{"seconds": 8, "prompt": "..."}, {"seconds": 8, "prompt": "..."}]}}
                  (FL2VA only; the segments generate back to back,
                  each continuing the previous segment's tail latent,
                  and return ONE stitched mp4; ignored on R2V
                  deployments, noted in the job meta).
    Any FL2VA job may add "interpolate": true for RIFE 24 -> 48 fps
                  interpolation (ignored on R2V deployments, noted in
                  the job meta).
    Batch:        {"input": {"batch": [{...}, {...}], "resolution": "480p"}}
    Health:       {"input": {"op": "health"}}  (SERVE_MODE=api / Pod deploy path)
    """
    job_id = job.get("id", "unknown")
    inp = job.get("input", {})

    watchdog.touch()

    if inp.get("op") == "health":
        if _COMFY_ERROR is not None:
            return {"status": "error", "error": str(_COMFY_ERROR)}
        if not _COMFY_READY.is_set():
            return {"status": "loading"}
        return {"status": "ok"}

    logger.info("Job %s started", job_id)

    try:
        _wait_for_comfy()

        if "batch" in inp:
            batch_items = inp["batch"]
            if not isinstance(batch_items, list) or len(batch_items) == 0:
                return {"status": "failed", "error": "batch must be a non-empty list."}
            if len(batch_items) > config.MAX_BATCH_SIZE:
                return {
                    "status": "failed",
                    "error": f"batch exceeds max size ({config.MAX_BATCH_SIZE}).",
                }
            shared_defaults = {k: v for k, v in inp.items() if k != "batch"}
            results = []
            for i, item in enumerate(batch_items):
                merged = {**shared_defaults, **item}
                item_id = f"{job_id}_b{i}"
                try:
                    params = validate_input(merged)
                    results.append(_run_job(item_id, params))
                except Exception as e:
                    logger.exception("Batch item %d failed: %s", i, e)
                    results.append(format_error(e))
            result = {
                "status": "completed",
                "results": results,
                "meta": {"model": config.model_tag()},
            }
        else:
            params = validate_input(inp)
            result = _run_job(job_id, params)

        logger.info("Job %s completed", job_id)
        return result

    except Exception as exc:
        logger.exception("Job %s failed: %s", job_id, exc)
        return format_error(exc)


# -- Startup ───────────────────────────────────────────────────────────────────

def _probe(msg: str) -> None:
    sys.stderr.write(f"[startup] {msg}\n")
    sys.stderr.flush()


try:
    _probe("entrypoint reached")
    threading.Thread(target=_boot_comfy_bg, name="comfy-boot", daemon=True).start()

    # No-op unless SERVE_MODE=api and RUNPOD_POD_ID/RUNPOD_API_KEY are present.
    watchdog.start()

    if config.SERVE_MODE == "api":
        sys.argv += [
            "--rp_serve_api",
            "--rp_api_host", "0.0.0.0",
            "--rp_api_port", config.POD_API_PORT,
        ]
        _probe(f"SERVE_MODE=api: rp_serve_api on port {config.POD_API_PORT}")
except BaseException as _e:
    sys.stderr.write(f"[startup] FATAL during warm-up: {type(_e).__name__}: {_e}\n")
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()
    raise

# KEEP THIS CALL AT MODULE LEVEL, UNINDENTED — RunPod's GitHub integration
# statically scans the repo for it and refuses to deploy ("handler not
# found") when it is wrapped in a try/except or a function.
runpod.serverless.start({"handler": handler})
