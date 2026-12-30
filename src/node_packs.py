"""Boot-time self-fetch of the ComfyUI custom-node packs the
long-video chaining and frame-interpolation features need.

Neither pack ships with ComfyUI core (this worker pins ComfyUI
0.36.0) and neither is part of the Model Cache snapshot, so —
exactly like the extra/speed LoRAs in src/storage.py — the worker
downloads them itself at boot, pinned to fixed upstream commits so
the node signatures src/workflow.py builds against cannot drift:

  ComfyUI-MiniMaxH3-PrefixStream (knoic, MIT)
      MiniMaxPrefixCacheConfig / MiniMaxPrefixCacheApplier /
      MiniMaxSaveLatent / MiniMaxLoadLatent / MiniMaxLongVideoStitcher
      — latent carry-over chaining (src/workflow.py's chain graphs).
      Its requirements (torch, safetensors, pillow) are already in
      the worker image.
  ComfyUI-Frame-Interpolation (Fannovel16, MIT)
      "RIFE VFI" — 24 -> 48 fps interpolation. The RIFE checkpoint
      itself is NOT in the repo zip: the node downloads it from the
      pack's GitHub release the first time it runs.
  comfyui-obvpm-timeline (chanon)
      H3LoadMCtx / H3MCtxPinSpec / H3MCtxApplyPins /
      H3TrimAndSaveVideoWithMCtx / H3Assemble — stateful OBVPM
      takes. Installed INSTEAD of PrefixStream on an OBVPM endpoint:
      OBVPM refuses a session where another pack has patched H3's
      PackedLayout, which PrefixStream does.
  Comfyui_Minimax_h3_latent_Upscaler (LBH-123-AI, original pack —
      NOT the Plus fork, which registers the same node id with
      different widgets and no temporal chunking)
      MinimaxH3LatentUpscaler3D — the latent upscaler half of the
      OBVPM whole-sequence upscale/refine. Its weights file is
      fetched separately at boot (storage.download_latent_upscaler).

A failed fetch never blocks boot: plain T2V/I2V/R2V jobs do not
need the packs. ensure_node_packs() returns a per-pack status the
handler keeps, and a job that asks for chaining or interpolation
while its pack is missing fails up front with a clear error instead
of dying inside ComfyUI with an unknown-node rejection.
"""

import io
import logging
import os
import shutil
import urllib.request
import zipfile

logger = logging.getLogger("minimax-h3-comfy")

PACK_PREFIX_STREAM = "ComfyUI-MiniMaxH3-PrefixStream"
PACK_FRAME_INTERPOLATION = "ComfyUI-Frame-Interpolation"
PACK_OBVPM_TIMELINE = "comfyui-obvpm-timeline"
PACK_LATENT_UPSCALER = "Comfyui_Minimax_h3_latent_Upscaler"

# name -> (pinned codeload zip URL, marker file proving the install)
_PACKS = {
    PACK_PREFIX_STREAM: (
        "https://codeload.github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream"
        "/zip/e5dc4cd12477acc83c742c6a8cb84167aac8fcac",
        "nodes.py",
    ),
    PACK_FRAME_INTERPOLATION: (
        "https://codeload.github.com/Fannovel16/ComfyUI-Frame-Interpolation"
        "/zip/26545cc2dd95bc3d27f056016300673bdeee78f5",
        "__init__.py",
    ),
    PACK_OBVPM_TIMELINE: (
        "https://codeload.github.com/chanon/comfyui-obvpm-timeline"
        "/zip/068a97b4786daef8d67277fe323297fb86d54a3f",
        "__init__.py",
    ),
    PACK_LATENT_UPSCALER: (
        "https://codeload.github.com/LBH-123-AI/"
        "Comfyui_Minimax_h3_latent_Upscaler"
        "/zip/f34cadb19f10fee7e36091b690cac39b4eb40573",
        "__init__.py",
    ),
}


def pack_available(custom_nodes_dir: str, name: str) -> bool:
    """True when pack `name` is present under custom_nodes_dir (its
    marker file exists) — i.e. a previous boot already fetched it."""
    _url, marker = _PACKS[name]
    return os.path.exists(os.path.join(custom_nodes_dir, name, marker))


def _install_pack(name: str, custom_nodes_dir: str) -> bool:
    url, marker = _PACKS[name]
    dest = os.path.join(custom_nodes_dir, name)
    if pack_available(custom_nodes_dir, name):
        logger.info("Node pack already present: %s", dest)
        return True
    tmp_dest = dest + ".tmp"
    try:
        logger.info("Fetching node pack %s -> %s", url, dest)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = resp.read()
        os.makedirs(custom_nodes_dir, exist_ok=True)
        if os.path.exists(tmp_dest):
            shutil.rmtree(tmp_dest)
        os.makedirs(tmp_dest)
        # The codeload zip wraps everything in one top folder
        # ("<repo>-<commit>/..."); strip that first component and
        # refuse anything that would land outside tmp_dest.
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for info in zf.infolist():
                parts = info.filename.split("/", 1)
                if len(parts) < 2 or not parts[1]:
                    continue
                rel = parts[1]
                target = os.path.normpath(os.path.join(tmp_dest, rel))
                if not target.startswith(os.path.normpath(tmp_dest) + os.sep):
                    raise ValueError(f"unsafe path in zip: {info.filename!r}")
                if info.is_dir():
                    os.makedirs(target, exist_ok=True)
                else:
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    with zf.open(info) as src, open(target, "wb") as out:
                        shutil.copyfileobj(src, out)
        if not os.path.exists(os.path.join(tmp_dest, marker)):
            raise ValueError(f"pack zip did not contain marker file {marker!r}")
        if os.path.exists(dest):
            shutil.rmtree(dest)
        os.replace(tmp_dest, dest)
        logger.info("Node pack ready: %s", dest)
        return True
    except Exception as e:
        logger.warning("Node pack %s could not be fetched (%s); "
                       "jobs needing it will fail with a clear error.", name, e)
        if os.path.exists(tmp_dest):
            shutil.rmtree(tmp_dest, ignore_errors=True)
        return False


def ensure_node_packs(custom_nodes_dir: str,
                      obvpm_enabled: bool = False) -> dict:
    """Fetch the packs this deployment needs into custom_nodes_dir
    (skipping ones already installed) and return
    {pack name: available?}. Never raises.

    An OBVPM endpoint gets ONLY the OBVPM timeline pack. PrefixStream
    is removed if a previous boot on this disk installed it, because
    its PackedLayout patch makes OBVPM's Apply Pins refuse the whole
    session; a legacy endpoint re-fetches it on its next boot.
    Frame interpolation is not part of OBVPM minimal mode."""
    if obvpm_enabled:
        prefix_dir = os.path.join(custom_nodes_dir, PACK_PREFIX_STREAM)
        if os.path.isdir(prefix_dir):
            logger.info(
                "Removing %s for OBVPM mode (PackedLayout conflict)",
                prefix_dir)
            shutil.rmtree(prefix_dir, ignore_errors=True)
        return {
            PACK_OBVPM_TIMELINE: _install_pack(
                PACK_OBVPM_TIMELINE, custom_nodes_dir),
            PACK_LATENT_UPSCALER: _install_pack(
                PACK_LATENT_UPSCALER, custom_nodes_dir),
            PACK_PREFIX_STREAM: False,
            PACK_FRAME_INTERPOLATION: pack_available(
                custom_nodes_dir, PACK_FRAME_INTERPOLATION),
        }
    return {
        name: _install_pack(name, custom_nodes_dir)
        for name in (PACK_PREFIX_STREAM, PACK_FRAME_INTERPOLATION)
    }
