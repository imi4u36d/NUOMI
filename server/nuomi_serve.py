#!/usr/bin/env python3
"""NUOMI engine server entry for the FLiTo image-to-3D model.

Wraps the upstream FLiTo FastAPI demo: the demo hardcodes `uvicorn.run(host=
"0.0.0.0")`, while NUOMI is a local engine and binds loopback only. It also
keeps the engine's memory bounded without changing the demo:

* Large MPS scaled_dot_product_attention calls are chunked along the query axis.
  PyTorch's MPS SDPA materializes the query x key matrix; FLiTo's mesh perceiver
  runs global cross attention with ~18k queries over 8192 latent tokens, and the
  MPS driver keeps that allocation resident outside PyTorch's caching allocator
  (~17 GB across the six blocks). Query rows are independent, so chunking gives
  the same result with a bounded peak and retained allocation.
* Model loading and the startup warmup leave the PyTorch MPS and MLX allocator
  caches at their high-water marks. Those caches are released after warmup and
  after each inference request; status polls (`/health`, `/models`) never
  trigger an allocator sweep.
"""

import asyncio
import gc
import json
import os
import runpy
import sys
import threading
import time

import uvicorn

_original_run = uvicorn.run

# Endpoints that run the model/decoders. Excludes `/health` and `/models`, which
# MIMI polls every second and which do no inference.
_HEAVY_PATHS = frozenset({
    "/preprocess",
    "/generate-stream",
    "/decode-sdf-mesh-stream",
    "/decode-pbr-mesh-stream",
})

# Chunk size for large unmasked MPS SDPA. Measured on M5 Max: 1024 rows keeps
# the residual MPS allocation ~3x lower than one full call at the same speed.
try:
    _SDPA_CHUNK_Q = int(os.environ.get("NUOMI_SDPA_CHUNK_Q", "1024"))
except ValueError:
    _SDPA_CHUNK_Q = 1024
_SDPA_CHUNK_Q = max(128, _SDPA_CHUNK_Q)
_SDPA_CHUNK_THRESHOLD = 8_000_000  # query_len * key_len
_DEFAULT_MODEL = "flito_1step"
_DEFAULT_MODELS_DIR = "~/Library/Application Support/NUOMI/models"
_heavy_ready = threading.Event()


def _release_device_caches() -> None:
    """Return PyTorch MPS / MLX cached blocks to the OS without dropping live weights."""
    gc.collect()
    try:
        import torch
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            # Let in-flight Metal work finish first: cached blocks that are still
            # referenced by a pending command buffer are not returned by empty_cache.
            sync = getattr(torch.mps, "synchronize", None)
            if sync is not None:
                sync()
            torch.mps.empty_cache()
    except Exception:
        pass
    try:
        import mlx.core as mx
        sync = getattr(mx, "synchronize", None)
        if sync is not None:
            sync()
        clear = getattr(mx, "clear_cache", None)
        if clear is None:
            metal = getattr(mx, "metal", None)
            clear = getattr(metal, "clear_cache", None) if metal is not None else None
        if clear is not None:
            clear()
    except Exception:
        pass


class _ReleaseAfterHeavyRequest:
    """ASGI wrapper: release device caches once a heavy response has been sent."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        heavy = scope.get("type") == "http" and scope.get("path") in _HEAVY_PATHS
        if not heavy:
            await self.app(scope, receive, send)
            return
        if not _heavy_ready.is_set():
            await asyncio.to_thread(_heavy_ready.wait)

        async def send_then_release(message):
            await send(message)
            if message.get("type") == "http.response.body" and not message.get("more_body", False):
                await asyncio.to_thread(_release_device_caches)

        await self.app(scope, receive, send_then_release)


def _patch_onnxruntime_arena() -> None:
    """Disable ONNX Runtime's CPU memory arena for the local background-removal model.

    BRIA RMBG-2.0 on CPU grows the arena to ~11-13 GB at 518 px and keeps it
    resident for the process lifetime. Allocating per node instead drops the
    post-preprocess footprint from ~14 GB to ~2.8 GB with the same output (and
    measured slightly faster preprocess).
    """
    try:
        import onnxruntime as ort
    except Exception:
        return
    original = ort.SessionOptions
    if getattr(original, "_nuomi_no_arena", False):
        return

    class SessionOptions(original):
        _nuomi_no_arena = True

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.enable_cpu_mem_arena = False

    ort.SessionOptions = SessionOptions


def _patch_mps_sdpa() -> None:
    """Chunk large unmasked MPS scaled_dot_product_attention along the query axis."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch
    import torch.nn.functional as F

    original = F.scaled_dot_product_attention
    if getattr(original, "_nuomi_chunked", False):
        return

    def chunked(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        q_len = query.shape[-2]
        k_len = key.shape[-2]
        if (
            query.device.type != "mps"
            or attn_mask is not None
            or is_causal
            or dropout_p != 0.0
            or q_len <= _SDPA_CHUNK_Q
            or q_len * k_len < _SDPA_CHUNK_THRESHOLD
        ):
            return original(
                query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
            )
        outs = [
            original(
                query[..., start:start + _SDPA_CHUNK_Q, :], key, value,
                attn_mask=None, dropout_p=0.0, is_causal=False, scale=scale, enable_gqa=enable_gqa,
            )
            for start in range(0, q_len, _SDPA_CHUNK_Q)
        ]
        return torch.cat(outs, dim=-2)

    chunked._nuomi_chunked = True
    F.scaled_dot_product_attention = chunked


def _run_generation_warmup(demo: dict) -> None:
    slots = demo.get("model_slots") or {}
    preprocess_image_at = demo.get("preprocess_image_at")
    preprocess_image = demo.get("preprocess_image")
    generate = demo.get("generate_3d_with_progress")
    np = demo.get("np")
    Image = demo.get("Image")
    if (
        not slots
        or not callable(preprocess_image_at)
        or not callable(preprocess_image)
        or not callable(generate)
        or np is None
        or Image is None
    ):
        return
    resolutions = sorted({slot.cond_px for slot in slots.values()})
    if not resolutions:
        return
    dummy_img = Image.fromarray(np.random.randint(0, 255, (resolutions[-1], resolutions[-1], 3), dtype=np.uint8))
    warmup_by_px = {
        px: d["rgba"]
        for px, d in preprocess_image_at(
            dummy_img, img_resolutions=resolutions, crop=False, remove_bg=False
        ).items()
    }
    preprocess_image(dummy_img, crop=False, remove_bg=True, img_resolution=resolutions[0], decontaminate=True)
    for slot in slots.values():
        for update in generate(
            slot=slot,
            sampling_steps=slot.default_sampling_steps,
            cfg_scale=slot.default_cfg_scale,
            cond_rgba=warmup_by_px[slot.cond_px],
            compress_spz=False,
            inference_mode=slot.default_inference_mode,
            ode_sampling_method=slot.default_ode_sampling_method,
        ):
            if isinstance(update, dict) and update.get("type") == "error":
                raise RuntimeError(update.get("message", "warmup generation failed"))


def _schedule_background_warmup() -> None:
    """Run the demo's generation warmup after the server is listening.

    SDF/PBR mesh warmups are deliberately skipped in background mode: they
    compile kernels that are only used by the mesh decoders (~1s on first use)
    and would otherwise keep the GPU busy past the point where the first user
    request is allowed to start.
    """
    def run() -> None:
        try:
            time.sleep(0.2)
            demo = getattr(sys.modules.get("__main__"), "__dict__", {})
            _run_generation_warmup(demo)
            print("[NUOMI] background generation warmup done", flush=True)
        except Exception as exc:
            print(f"[NUOMI] background generation warmup skipped: {exc}", flush=True)
        finally:
            try:
                _release_device_caches()
            except Exception:
                pass
            _heavy_ready.set()

    threading.Thread(target=run, name="nuomi-warmup", daemon=True).start()


def _run_loopback(app, *args, **kwargs):
    kwargs["host"] = "127.0.0.1"
    _release_device_caches()
    mode = os.environ.get("NUOMI_WARMUP_MODE", "background")
    if mode == "background":
        _schedule_background_warmup()
    else:
        _heavy_ready.set()
    if app is not None:
        app = _ReleaseAfterHeavyRequest(app)
    return _original_run(app, *args, **kwargs)


uvicorn.run = _run_loopback


def _invoke_cwd() -> str:
    return os.environ.get("NUOMI_INVOKE_CWD") or os.getcwd()


def _abs_path(value: str, base: str | None = None) -> str:
    path = os.path.expanduser(value)
    if not os.path.isabs(path):
        path = os.path.join(base or _invoke_cwd(), path)
    return os.path.normpath(path)


def _is_url(value: str) -> bool:
    return value.startswith(("http://", "https://"))


def _read_manifest(bundle: str) -> dict:
    path = os.path.join(bundle, "model.json")
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"nuomi: cannot read model manifest {path}: {exc}")
    if not isinstance(data, dict):
        raise SystemExit(f"nuomi: model manifest {path} must be a JSON object")
    return data


def _asset(value: str, bundle: str | None) -> str:
    """Resolve a checkpoint / voxel-decoder value: URL, 'none', or local path."""
    value = value.strip()
    if _is_url(value):
        return value
    if value.lower() in ("none", "off", "false"):
        return "none"
    path = _abs_path(value)
    if not os.path.isfile(path) and bundle:
        candidate = _abs_path(value, bundle)
        if os.path.isfile(candidate):
            path = candidate
    if not os.path.isfile(path):
        raise SystemExit(f"nuomi: model file not found: {value} (resolved to {path})")
    return path


def _auto_checkpoint(bundle: str) -> str:
    try:
        files = sorted(os.listdir(bundle))
    except OSError as exc:
        raise SystemExit(f"nuomi: cannot read model directory {bundle}: {exc}")
    preferred = os.path.join(bundle, "flito_1step.ckpt")
    if os.path.isfile(preferred):
        return preferred
    ckpts = [f for f in files if f.endswith(".ckpt")]
    main = [f for f in ckpts if "voxel" not in f.lower()]
    if len(main) == 1:
        return os.path.join(bundle, main[0])
    if len(ckpts) == 1:
        return os.path.join(bundle, ckpts[0])
    if not ckpts:
        raise SystemExit(f"nuomi: no .ckpt file in model directory {bundle}")
    raise SystemExit(
        f"nuomi: cannot pick a checkpoint in {bundle}; set 'checkpoint' in model.json "
        f"(found: {', '.join(ckpts)})"
    )


def _auto_voxel_decoder(bundle: str) -> str:
    preferred = os.path.join(bundle, "lito_new_ft_voxel.ckpt")
    if os.path.isfile(preferred):
        return preferred
    try:
        files = sorted(os.listdir(bundle))
    except OSError:
        return "none"
    voxel = [f for f in files if f.endswith(".ckpt") and "voxel" in f.lower()]
    if len(voxel) == 1:
        return os.path.join(bundle, voxel[0])
    return "none"


def _bundle_config(bundle: str, model_id: str, checkpoint_override: str | None,
                   voxel_override: str | None) -> dict:
    manifest = _read_manifest(bundle)
    model_id = str(manifest.get("id") or model_id or os.path.basename(bundle)).strip() or "model"
    raw_name = manifest.get("name")
    display_name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else None

    if checkpoint_override:
        checkpoint = _asset(checkpoint_override, None)
    else:
        raw_checkpoint = manifest.get("checkpoint", manifest.get("checkpoint_url"))
        if isinstance(raw_checkpoint, str) and raw_checkpoint.strip():
            checkpoint = _asset(raw_checkpoint, bundle)
        else:
            checkpoint = _auto_checkpoint(bundle)

    if voxel_override is not None:
        voxel_decoder = _asset(voxel_override, bundle)
    elif "voxel_decoder" in manifest or "voxel_decoder_checkpoint_url" in manifest:
        raw_voxel = manifest.get("voxel_decoder", manifest.get("voxel_decoder_checkpoint_url"))
        voxel_decoder = _asset(raw_voxel, bundle) if isinstance(raw_voxel, str) else "none"
    else:
        voxel_decoder = _auto_voxel_decoder(bundle)

    def optional_dir(key: str):
        raw = manifest.get(key)
        if raw is None:
            return None
        if not isinstance(raw, str) or not raw.strip():
            raise SystemExit(f"nuomi: invalid '{key}' in {bundle}/model.json: expected a directory name")
        path = _abs_path(raw.strip(), bundle)
        if not os.path.isdir(path):
            raise SystemExit(f"nuomi: '{key}' directory not found: {path}")
        return path

    return {
        "id": model_id,
        "name": display_name,
        "checkpoint": checkpoint,
        "voxel_decoder": voxel_decoder,
        "bundle": bundle,
        "torch_home": optional_dir("torch_home"),
        "u2net_home": optional_dir("u2net_home"),
    }


def _find_named_bundle(models_dir: str, name: str):
    directory = os.path.join(models_dir, name)
    if os.path.isdir(directory):
        return directory, name, None
    file_name = name if name.endswith(".ckpt") else name + ".ckpt"
    file_path = os.path.join(models_dir, file_name)
    if os.path.isfile(file_path):
        return os.path.dirname(file_path), os.path.splitext(os.path.basename(file_path))[0], file_path
    try:
        entries = sorted(os.listdir(models_dir))
    except OSError:
        entries = []
    matches = []
    for entry in entries:
        path = os.path.join(models_dir, entry)
        if not os.path.isdir(path):
            continue
        try:
            manifest = _read_manifest(path)
        except SystemExit:
            continue
        if str(manifest.get("id", "")).strip() == name:
            matches.append(path)
    if len(matches) > 1:
        raise SystemExit(f"nuomi: model id {name!r} matches multiple directories in {models_dir}")
    if len(matches) == 1:
        return matches[0], name, None
    return None


def _legacy_model_roots() -> list[str]:
    runtime = os.environ.get("NUOMI_RUNTIME_ROOT")
    if not runtime:
        demo = os.environ.get("NUOMI_FLITO_DEMO", "")
        if demo:
            runtime = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(demo))))
    if not runtime:
        return []
    return [
        os.path.join(runtime, "artifacts", "checkpoints", "v1.0"),
        os.path.join(runtime, "artifacts", "checkpoints"),
    ]


def _resolve_model_config(voxel_override: str | None) -> dict:
    models_dir = _abs_path(os.environ.get("NUOMI_MODELS_DIR") or _DEFAULT_MODELS_DIR)
    selector = (os.environ.get("NUOMI_MODEL") or _DEFAULT_MODEL).strip() or _DEFAULT_MODEL
    model_explicit = os.environ.get("NUOMI_MODEL_EXPLICIT") == "1"
    models_dir_explicit = os.environ.get("NUOMI_MODELS_DIR_EXPLICIT") == "1"

    if _is_url(selector):
        return {
            "id": os.path.basename(selector),
            "name": None,
            "checkpoint": selector,
            "voxel_decoder": voxel_override,
            "bundle": None,
        }

    expanded = os.path.expanduser(selector)
    is_path = os.path.isabs(expanded) or os.sep in expanded or expanded.startswith(".") or os.path.exists(_abs_path(expanded))
    if is_path:
        path = _abs_path(expanded)
        if os.path.isdir(path):
            return _bundle_config(path, os.path.basename(os.path.normpath(path)), None, voxel_override)
        if os.path.isfile(path):
            return _bundle_config(os.path.dirname(path), os.path.splitext(os.path.basename(path))[0],
                                  path, voxel_override)
        candidate = os.path.join(models_dir, expanded)
        if os.path.isdir(candidate):
            return _bundle_config(candidate, os.path.basename(os.path.normpath(candidate)), None, voxel_override)
        raise SystemExit(f"nuomi: model path not found: {selector} (resolved to {path})")

    found = _find_named_bundle(models_dir, selector)
    if found:
        bundle, model_id, checkpoint_override = found
        return _bundle_config(bundle, model_id, checkpoint_override, voxel_override)

    if not models_dir_explicit:
        for legacy in _legacy_model_roots():
            ckpt = os.path.join(legacy, selector + ".ckpt")
            if os.path.isfile(ckpt):
                return _bundle_config(legacy, selector, ckpt, voxel_override)

    if not model_explicit:
        try:
            entries = sorted(os.listdir(models_dir))
        except OSError:
            entries = []
        candidates = []
        for entry in entries:
            path = os.path.join(models_dir, entry)
            if not os.path.isdir(path):
                continue
            if os.path.isfile(os.path.join(path, "model.json")):
                candidates.append(path)
                continue
            try:
                if any(f.endswith(".ckpt") and "voxel" not in f.lower() for f in os.listdir(path)):
                    candidates.append(path)
            except OSError:
                pass
        if len(candidates) == 1:
            return _bundle_config(candidates[0], os.path.basename(candidates[0]), None, voxel_override)

    searched = [models_dir]
    if not models_dir_explicit:
        searched += _legacy_model_roots()
    raise SystemExit(
        f"nuomi: model {selector!r} not found (searched: {', '.join(searched)}); "
        "use --models-dir DIR / --model PATH or download a model bundle first"
    )


def _arg_value(args: list[str], flag: str) -> str | None:
    for index, arg in enumerate(args):
        if arg == flag and index + 1 < len(args):
            return args[index + 1]
        if arg.startswith(flag + "="):
            return arg.split("=", 1)[1]
    return None


def _apply_model_env(config: dict) -> None:
    if config.get("torch_home"):
        os.environ["TORCH_HOME"] = config["torch_home"]
    if config.get("u2net_home"):
        os.environ["U2NET_HOME"] = config["u2net_home"]


def _check_auxiliary_assets(demo_args: list[str]) -> None:
    """Fail before startup if auxiliary weights are absent instead of downloading them."""
    rembg_model = _arg_value(demo_args, "--rembg_model") or "bria-rmbg"
    rembg_device = _arg_value(demo_args, "--rembg_device") or "cpu"
    if rembg_device != "mps":
        u2net_home = os.path.expanduser(
            os.environ.get("U2NET_HOME")
            or os.path.join(os.environ.get("XDG_DATA_HOME", "~"), ".u2net")
        )
        model_path = os.path.join(u2net_home, f"{rembg_model}.onnx")
        if not os.path.isfile(model_path):
            raise SystemExit(
                f"nuomi: background-removal model missing: {model_path}; "
                "install the model package via the MIMI model marketplace (startup never downloads models)"
            )

    torch_home = os.path.expanduser(os.environ.get("TORCH_HOME") or "~/.cache/torch")
    hub = os.path.join(torch_home, "hub")
    required = [
        os.path.join(hub, "facebookresearch_dinov2_main", "hubconf.py"),
        os.path.join(hub, "checkpoints", "dinov2_vitl14_reg4_pretrain.pth"),
        os.path.join(hub, "checkpoints", "vgg16-397923af.pth"),
    ]
    missing = [path for path in required if not os.path.isfile(path)]
    if missing:
        raise SystemExit(
            "nuomi: required DINOv2/VGG16 runtime weights missing: " + ", ".join(missing) +
            "; install the model package via the MIMI model marketplace (startup never downloads models)"
        )


def _with_model_args(demo_args: list[str]) -> list[str]:
    if any(arg == "--checkpoint_url" or arg.startswith("--checkpoint_url=") for arg in demo_args):
        return demo_args
    voxel_override = os.environ.get("NUOMI_VOXEL_DECODER") or None
    config = _resolve_model_config(voxel_override)
    _apply_model_env(config)
    _check_auxiliary_assets(demo_args)
    extra = ["--checkpoint_url", config["checkpoint"]]
    has_voxel = any(
        arg == "--voxel_decoder_checkpoint_url" or arg.startswith("--voxel_decoder_checkpoint_url=")
        for arg in demo_args
    )
    if config["voxel_decoder"] is not None and not has_voxel:
        extra += ["--voxel_decoder_checkpoint_url", config["voxel_decoder"]]
    has_name = any(arg == "--name" or arg.startswith("--name=") for arg in demo_args)
    if config["name"] and not has_name:
        extra += ["--name", config["name"]]
    print(
        f"[NUOMI] model {config['id']}: checkpoint={config['checkpoint']} "
        f"voxel_decoder={config['voxel_decoder']}",
        flush=True,
    )
    return demo_args + extra


def main() -> None:
    demo = os.environ.get("NUOMI_FLITO_DEMO")
    if not demo or not os.path.isfile(demo):
        raise SystemExit(
            "NUOMI_FLITO_DEMO is not set to the ml-flito demo script; run bin/nuomi serve"
        )
    demo_args = _with_model_args(sys.argv[1:])
    _patch_mps_sdpa()
    _patch_onnxruntime_arena()
    sys.argv = [demo, *demo_args]
    runpy.run_path(demo, run_name="__main__")


if __name__ == "__main__":
    main()
