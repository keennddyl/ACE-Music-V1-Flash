"""Unit tests for MUSA S5000 acceleration hooks, vocab slicing, and pause events.

All tests run without a GPU, MUSA driver, or model weights.
"""

import importlib.util
import os
import sys
import types
import unittest
from unittest import mock

HAVE_TORCH = importlib.util.find_spec("torch") is not None


class HoldEventTests(unittest.TestCase):
    def test_controls_resumed_tracks_direct_hold_calls_and_messages(self):
        from acemusic.lm.stages import Controls

        controls = Controls()
        self.assertFalse(controls.hold.is_set())
        self.assertTrue(controls.resumed.is_set())

        controls.apply({"control": "pause"})
        self.assertTrue(controls.hold.is_set())
        self.assertFalse(controls.resumed.is_set())

        controls.apply({"control": "resume"})
        self.assertFalse(controls.hold.is_set())
        self.assertTrue(controls.resumed.is_set())

        # Direct hold.set()/clear() (used by tests) must keep resumed in sync too.
        controls.hold.set()
        self.assertFalse(controls.resumed.is_set())
        controls.hold.clear()
        self.assertTrue(controls.resumed.is_set())

    def test_w0_self_pause_respects_repeat_guard_held_tail(self):
        """Self-pause fires only when RepeatGuard actually releases token #WINDOW_FRAMES."""
        from pathlib import Path
        from threading import Lock, Thread
        from acemusic.backend.pytorch import lm as lm_mod
        from acemusic.backend.pytorch.lm import AceMusicFlashLoopLM
        from acemusic.lm.stages import Cancel, RepeatGuard

        class _FakeOutput:
            def __init__(self, ids, finished):
                self.token_ids = ids
                self.finish_reason = "stop" if finished else None
                self.stop_reason = None

        class _FakeReq:
            def __init__(self, req_id, ids, finished):
                self.request_id = req_id
                self.finished = finished
                self.num_cached_tokens = 0
                self.outputs = [_FakeOutput(list(ids), finished)]

        model = object.__new__(AceMusicFlashLoopLM)
        model.first, model.last, model.text_limit = 100, 200, 50
        model.context, model.apc, model.split_vocab = 24576, False, False
        model.musa, model.self_pause_w0, model.fast_abc, model._vocab_slice = True, True, False, False
        model.holding = Lock()
        model.rows.pause_w0 = True
        model.Sampling = dict
        model.tokenizer = mock.Mock()
        model.sampling = {
            "music": {"temperature": 1.0, "top_k": 100, "top_p": 0.95, "penalty": 1.2, "window": 50}
        }
        pauses = []

        def fake_hold():
            pauses.append(True)
            model.controls.hold.clear()

        model.hold = fake_hold

        # Step 1 produces 4 tokens (101, 102, 103, 104): RepeatGuard holds [104], releases 3 (< 4).
        # Step 2 produces 2 tokens (105, 106): RepeatGuard releases [104, 105] -> emitted = 5 (>= 4)!
        batches = [([101, 102, 103, 104], False), ([101, 102, 103, 104, 105, 106], True)]
        model.outputs = lambda req_id, *_a: (_FakeReq(req_id, ids, fin) for ids, fin in batches)

        emitted_events = []
        cancel = Cancel(Path("unused"))
        guard = RepeatGuard(
            cancel,
            lambda ev, **kw: emitted_events.append((ev, kw)),
            limit=16,
            first=100,
            last=200,
            emitted=0,
        )
        state = {"stage": "music", "prefix": [1], "ids": [], "music_tokens": []}
        with (
            mock.patch.object(lm_mod, "WINDOW_FRAMES", 4),
            mock.patch("acemusic.lm.contract.stop_token_ids", return_value={99}),
        ):
            model.sample(state, seed=1, limit=20, cancel=guard, emit=guard)

        # Step 1 only released 3 tokens (< 4), so self-pause must NOT trigger on step 1;
        # step 2 is finished=True, so self-pause does not block a finished request.
        self.assertEqual(pauses, [])

        # Repeat with step 2 NOT finished -> w0_self_paused must fire right before step 2 delta!
        emitted_events.clear()
        batches2 = [
            ([101, 102, 103, 104], False),
            ([101, 102, 103, 104, 105, 106], False),
            ([101, 102, 103, 104, 105, 106, 107], True),
        ]
        model.outputs = lambda req_id, *_a: (_FakeReq(req_id, ids, fin) for ids, fin in batches2)
        guard2 = RepeatGuard(
            cancel,
            lambda ev, **kw: emitted_events.append((ev, kw)),
            limit=16,
            first=100,
            last=200,
            emitted=0,
        )
        state2 = {"stage": "music", "prefix": [1], "ids": [], "music_tokens": []}
        with (
            mock.patch.object(lm_mod, "WINDOW_FRAMES", 4),
            mock.patch("acemusic.lm.contract.stop_token_ids", return_value={99}),
        ):
            model.sample(state2, seed=1, limit=20, cancel=guard2, emit=guard2)

        self.assertEqual(len(pauses), 1)
        names = [ev for ev, _ in emitted_events]
        idx = names.index("w0_self_paused")
        # Right after w0_self_paused comes the delta that crosses WINDOW_FRAMES=4.
        self.assertEqual(names[idx + 1], "delta")
        total_after_pause = sum(len(kw["music_tokens"]) for ev, kw in emitted_events[: idx + 2] if ev == "delta")
        self.assertGreaterEqual(total_after_pause, 4)


class MusaPluginTests(unittest.TestCase):
    def test_mp31_w4a16_kernel_satisfies_musa_int4_check(self):
        from acemusic.backend.pytorch import lm_plugin

        fake_mod = types.ModuleType("vllm.model_executor.kernels.linear.mixed_precision.musa_w4a16")
        fake_mod.MusaMP31W4A16LinearKernel = object
        modules = {
            "vllm": types.ModuleType("vllm"),
            "vllm.model_executor": types.ModuleType("vllm.model_executor"),
            "vllm.model_executor.kernels": types.ModuleType("vllm.model_executor.kernels"),
            "vllm.model_executor.kernels.linear": types.ModuleType("vllm.model_executor.kernels.linear"),
            "vllm.model_executor.kernels.linear.mixed_precision": types.ModuleType(
                "vllm.model_executor.kernels.linear.mixed_precision"
            ),
            "vllm.model_executor.kernels.linear.mixed_precision.musa_w4a16": fake_mod,
        }
        with mock.patch.dict(sys.modules, modules):
            self.assertTrue(lm_plugin._musa_w4a16_kernel_covers_int4())


class MusaSamplingParamsTests(unittest.TestCase):
    def _worker(self, *, musa=False, vocab_slice=False, fast_abc=False):
        from acemusic.backend.pytorch.lm import AceMusicFlashLoopLM

        lm = object.__new__(AceMusicFlashLoopLM)
        recipe = {"temperature": 1.0, "top_k": 30, "top_p": 0.9, "penalty": 1.0, "window": 0}
        lm.sampling = {"plan": recipe, "abc": recipe, "music": recipe}
        lm.first, lm.last, lm.text_limit = 30, 57, 20
        lm.split_vocab = False
        lm.musa = musa
        lm._vocab_slice = vocab_slice
        lm.fast_abc = fast_abc
        lm.tokenizer = mock.Mock()
        lm.Sampling = dict
        return lm

    def test_musa_vocab_slice_blocks_text_prefix_in_music_stage(self):
        lm = self._worker(musa=True, vocab_slice=True, fast_abc=True)
        with (
            mock.patch("acemusic.lm.contract.cot_stop_token_ids", return_value={22}),
            mock.patch("acemusic.lm.contract.stop_token_ids", return_value={24, 25}),
        ):
            score = lm.sampling_params("abc", 1, 10)
            music = lm.sampling_params("music", 1, 10)
        self.assertFalse(score["detokenize"])
        self.assertNotIn("stop", score)
        self.assertEqual(music["extra_args"], {"ace_vocab_block": [0, 19]})

    def test_musa_vocab_slice_skips_block_when_stop_token_below_limit(self):
        lm = self._worker(musa=True, vocab_slice=True)
        with mock.patch("acemusic.lm.contract.stop_token_ids", return_value={5, 25}):
            music = lm.sampling_params("music", 1, 10)
        self.assertNotIn("extra_args", music)


class SlicedVocabProcessorTests(unittest.TestCase):
    def setUp(self):
        interface = types.ModuleType("interface")
        interface.LogitsProcessor = object
        names = [
            "vllm",
            "vllm.v1",
            "vllm.v1.worker",
            "vllm.v1.worker.gpu",
            "vllm.v1.worker.gpu.sample",
            "vllm.v1.worker.gpu.sample.logits_processor",
        ]
        modules = {name: types.ModuleType(name) for name in names}
        modules["vllm.v1.worker.gpu.sample.logits_processor.interface"] = interface
        patcher = mock.patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        for mod_name in (
            "acemusic.backend.pytorch.lm_vocab_limit",
            "acemusic.backend.pytorch.lm_window_penalty",
            "acemusic.backend.pytorch.musa.lm_processors",
        ):
            sys.modules.pop(mod_name, None)
            self.addCleanup(sys.modules.pop, mod_name, None)

    @unittest.skipUnless(HAVE_TORCH, "torch is not installed")
    def test_active_vocab_range_and_sliced_masking(self):
        import numpy as np
        import torch
        from acemusic.backend.pytorch.musa.lm_processors import SlicedTextVocabLimit

        states = types.SimpleNamespace(device="cpu", max_num_reqs=4, vocab_size=64)
        proc = SlicedTextVocabLimit(None, states)
        proc.add_request(0, types.SimpleNamespace(extra_args={"ace_vocab_limit": 20}))
        proc.add_request(1, types.SimpleNamespace(extra_args={"ace_vocab_block": [0, 19]}))
        proc.add_request(2, types.SimpleNamespace(extra_args={"ace_vocab_block": [30, 57]}))
        proc.apply_staged_writes()

        self.assertEqual(proc.get_active_vocab_range(np.array([0])), (0, 20))
        self.assertEqual(proc.get_active_vocab_range(np.array([1])), (20, 64))
        self.assertIsNone(proc.get_active_vocab_range(np.array([2])))
        self.assertIsNone(proc.get_active_vocab_range(np.array([0, 1])))

        # Music slice [20, 64) has no overlap with block [0, 19] -> no logits masked.
        ctx = types.SimpleNamespace(idx_mapping_np=np.array([1]), expanded_idx_mapping=torch.tensor([1]))
        logits = torch.zeros(1, 44)
        out = proc.apply_sliced(logits, ctx, vocab_offset=20)
        self.assertFalse(out.isinf().any())


@unittest.skipUnless(HAVE_TORCH, "torch is not installed")
class MusaSolverTimesTests(unittest.TestCase):
    def test_solver_times_match_flow_sample_for_every_sampler(self):
        import torch
        from acemusic.backend.pytorch.dit_sampling import flow_sample
        from acemusic.backend.pytorch.musa.dit import _solver_times
        from acemusic.solver import evaluations

        for sampler, steps in (("ab3", 15), ("midpoint", 16), ("euler", 16)):
            with self.subTest(sampler=sampler, steps=steps):
                nfe = evaluations(sampler, steps)
                seen = []

                def predict(x0, eps, raw_t):
                    seen.append(raw_t)
                    return torch.zeros_like(x0)

                flow_sample(sampler, predict, torch.zeros(4, 2), nfe, shift=3.0)
                expected = _solver_times(sampler, nfe, shift=3.0)
                self.assertEqual(len(expected), len(seen))
                for got, ref in zip(expected, seen):
                    self.assertAlmostEqual(got, ref, places=6)

    def test_audio_classes_selection(self):
        import torch
        from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
        from acemusic.backend.pytorch.dit import AceMusicFlashDiT
        from acemusic.backend.pytorch.worker import audio_classes

        self.assertEqual(audio_classes(torch.device("cpu")), (AceMusicFlashDiT, AceMusicFlashAudioDecoder))
        fake_musa = types.SimpleNamespace(type="musa")
        with mock.patch.dict(os.environ, {"ACEMUSIC_MUSA_AUDIO_OPT": "0"}):
            self.assertEqual(audio_classes(fake_musa), (AceMusicFlashDiT, AceMusicFlashAudioDecoder))


if __name__ == "__main__":
    unittest.main()
