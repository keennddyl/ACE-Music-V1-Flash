"""The resident audio worker: one request protocol for every backend.

A backend supplies its two models and the conversion between NumPy arrays and its own
tensors. The requests, the files they read and write and the replies are the same everywhere:

- ``{"prefetch_condition": true}`` starts reading parked text-encoder weights into memory
  when a song begins, and replies at once;
- ``{"prepare_condition": condition}`` encodes the text condition ahead of the first window;
- ``{"music_tokens": ..., "condition": ..., "reference": path, "out": path, ...}`` runs the DiT and saves
  the latent;
- ``{"latent": path, "out": path, ...}`` runs the audio decoder and saves stereo PCM.
"""

import inspect
import json
from multiprocessing import shared_memory
import sys
from time import perf_counter
import traceback

import numpy as np

from ..solver import DEFAULT_SAMPLER, default_steps
from ..host.encoding import utf8_streams
from ..host.loading import WarmupTimer
from ..host.logging_setup import configure, get_logger
from ..timeline import SAMPLE_RATE, SAMPLES_PER_FRAME

log = get_logger("audio")


def audio_handler(dit, decoder, *, backend, to_array, to_numpy, measure=None):
    """Answer the coordinator's requests with ``dit`` and ``decoder``.

    ``to_array`` moves a NumPy array to the backend's device and ``to_numpy`` brings a result
    back. ``measure`` returns extra fields for every reply, such as the device's memory use.
    """
    shm_cache = {}
    cached_latent = {"key": None, "tensor": None}
    has_skip_sync = "skip_final_sync" in inspect.signature(dit.generate).parameters

    def get_shm(name):
        shm = shm_cache.get(name)
        if shm is None:
            shm = shared_memory.SharedMemory(name=name)
            try:
                from multiprocessing import resource_tracker

                resource_tracker.unregister(shm._name, "shared_memory")
            except Exception:
                pass
            shm_cache[name] = shm
        return shm

    def read_shm(spec):
        shm = get_shm(spec["name"])
        return np.ndarray(tuple(spec["shape"]), dtype=np.float32, buffer=shm.buf).copy()

    def write_shm(name, arr):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        shm = get_shm(name)
        view = np.ndarray(arr.shape, dtype=np.float32, buffer=shm.buf)
        np.copyto(view, arr)
        return list(arr.shape)

    def make_event():
        if backend != "pytorch":
            return None
        import torch

        if hasattr(torch, "musa") and torch.musa.is_available():
            return torch.musa.Event(enable_timing=True)
        if torch.cuda.is_available():
            return torch.cuda.Event(enable_timing=True)
        return None

    def load_reference(request):
        if "shm_ref" in request:
            return to_array(read_shm(request["shm_ref"]))
        return to_array(np.load(request["reference"], allow_pickle=False))

    def denoise(request):
        sampler = request.get("sampler", DEFAULT_SAMPLER)
        scale = request.get("cfg_scale")
        fused_fp = bool(request.get("fused_first_piece"))
        fused_dec = bool(request.get("fused_decode"))
        ev0 = make_event() if (fused_fp or fused_dec) else None
        ev1 = make_event() if (fused_fp or fused_dec) else None
        if ev0 is not None:
            ev0.record()
        t_dit = perf_counter()
        latent, metrics = dit.generate(
            request["music_tokens"],
            request["condition"],
            load_reference(request),
            seed=request["seed"],
            redo=request["redo"],
            steps=request.get("steps") or default_steps(sampler),
            scale=1.0 if scale is None else scale,
            sampler=sampler,
            full_context=bool(request.get("full_context")),
            **({"skip_final_sync": (fused_fp or fused_dec)} if has_skip_sync else {}),
        )
        if ev1 is not None:
            ev1.record()
        if request.get("cache_latent_key"):
            cached_latent["key"] = request["cache_latent_key"]
            cached_latent["tensor"] = latent

        if fused_fp:
            t_fp = perf_counter()
            audio = next(decoder.iter_pcm(latent, start_sample=0))
            stable_end = request.get("stable_pcm_end")
            if stable_end is not None:
                audio = audio[:stable_end]
            pcm = to_numpy(audio)
            fp_frames = len(pcm) // SAMPLES_PER_FRAME
            pcm_shape = write_shm(request["shm_pcm"], pcm)
            lat_shape = write_shm(request["shm_lat"], to_numpy(latent[:fp_frames]))
            t_end = perf_counter()
            if ev0 is not None and ev1 is not None:
                dit_s = ev0.elapsed_time(ev1) / 1000.0
                fp_s = max(0.0, (t_end - t_dit) - dit_s)
            else:
                dit_s = metrics.get("seconds", 0.0)
                fp_s = t_end - t_fp
            metrics["seconds"] = dit_s
            return {
                "dit": {**metrics, "backend": backend},
                "first_piece": {
                    "samples": len(pcm),
                    "seconds": fp_s,
                    "pcm_start": 0,
                    "codec_tail": 0,
                    "backend": backend,
                    "pcm_shape": pcm_shape,
                    "lat_shape": lat_shape,
                },
            }

        if fused_dec:
            t_dec = perf_counter()
            start = request.get("pcm_start", 0)
            audio = decoder.decode(latent, start_sample=start)
            pcm = to_numpy(audio)
            pcm_shape = write_shm(request["shm_pcm"], pcm)
            lat_shape = write_shm(request["shm_lat"], to_numpy(latent))
            t_end = perf_counter()
            if ev0 is not None and ev1 is not None:
                dit_s = ev0.elapsed_time(ev1) / 1000.0
                dec_s = max(0.0, (t_end - t_dit) - dit_s)
            else:
                dit_s = metrics.get("seconds", 0.0)
                dec_s = t_end - t_dec
            metrics["seconds"] = dit_s
            return {
                "dit": {**metrics, "backend": backend},
                "decoder": {
                    "samples": len(pcm),
                    "seconds": dec_s,
                    "pcm_start": start,
                    "codec_tail": 0,
                    "backend": backend,
                    "pcm_shape": pcm_shape,
                    "lat_shape": lat_shape,
                },
            }

        if "shm_lat" in request:
            metrics["lat_shape"] = write_shm(request["shm_lat"], to_numpy(latent))
        else:
            np.save(request["out"], to_numpy(latent), allow_pickle=False)
        # The coordinator reports each window; this detail stays in the audio log.
        log.debug(
            "DiT: {} frames ({} padded), {} steps, {} in {:.2f} s",
            metrics.get("frames", len(request["music_tokens"])),
            metrics.get("model_frames", "?"),
            metrics.get("steps", "?"),
            metrics.get("sampler", sampler),
            metrics.get("seconds", 0.0),
        )
        return {**metrics, "backend": backend}

    def decode(request):
        started = perf_counter()
        use_key = request.get("use_cached_latent")
        if use_key and cached_latent["key"] == use_key and cached_latent["tensor"] is not None:
            latent = cached_latent["tensor"]
        elif "shm_lat_in" in request:
            latent = to_array(read_shm(request["shm_lat_in"]))
        else:
            latent = to_array(np.load(request["latent"], allow_pickle=False))
        start = request.get("pcm_start", 0)
        if request.get("first_piece"):
            # The first stable piece of a window, published while the rest is still decoding.
            audio = next(decoder.iter_pcm(latent, start_sample=start))
        else:
            audio = decoder.decode(latent, start_sample=start)
        pcm = to_numpy(audio)
        extra = {}
        if "shm_pcm" in request:
            extra["pcm_shape"] = write_shm(request["shm_pcm"], pcm)
            if request.get("shm_lat_out"):
                extra["lat_shape"] = write_shm(request["shm_lat_out"], to_numpy(latent))
        else:
            np.save(request["out"], pcm, allow_pickle=False)
        seconds = perf_counter() - started
        log.debug(
            "decoder: {} samples from sample {} in {:.2f} s ({:.1f}x realtime)",
            len(pcm),
            start,
            seconds,
            len(pcm) / SAMPLE_RATE / seconds if seconds > 0 else 0.0,
        )
        return {"samples": len(pcm), "seconds": seconds, "pcm_start": start, "codec_tail": 0, "backend": backend, **extra}

    def handle(request):
        if "prefetch_condition" in request:
            # Optional: backends without parked encoders have nothing to read ahead.
            prefetch = getattr(dit, "prefetch_condition", None)
            return prefetch() if prefetch is not None else {"prefetch": False}
        if "prepare_condition" in request:
            log.debug("encoding the text condition")
            seed = request.get("seed")
            if seed is not None:
                try:
                    result = dit.prepare_condition(request["prepare_condition"], seed=seed)
                except TypeError:
                    result = dit.prepare_condition(request["prepare_condition"])
            else:
                result = dit.prepare_condition(request["prepare_condition"])
            log.debug("condition encoded in {:.2f} s (cache {})", result.get("seconds", 0.0), result.get("cache_hits"))
            return result
        result = decode(request) if ("latent" in request or "use_cached_latent" in request) else denoise(request)
        if measure is not None:
            result.update(measure())
        return result

    return handle


def serve_requests(output, ready, handle):
    """Publish readiness once and answer each coordinator request on the same stream."""
    # Replies carry paths and messages from any script; the parent reads UTF-8 everywhere.
    # ``output`` is named explicitly: a worker has already pointed sys.stdout at its stderr.
    utf8_streams(output, sys.stderr)
    configure(f"audio/{ready.get('backend', '?')}")
    log.debug("audio worker ready: {}", ready)
    print(json.dumps(ready), file=output, flush=True)
    warmup_timer = WarmupTimer(output)
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            component = "decoder" if ("latent" in request or "use_cached_latent" in request) else "dit"
            with warmup_timer.measure(component, request.pop("_warmup", False)):
                reply = {"result": handle(request)}
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            reply = {"error": str(error)}
        print(json.dumps(reply), file=output, flush=True)
