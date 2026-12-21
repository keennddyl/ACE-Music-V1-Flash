"""Plan, ABC score and music-token stages of the language model, shared by every runtime.

A runtime (``backend/mlx/lm.py``, ``backend/pytorch/lm.py``) loads the model and samples one
stage; ``LMStages.run`` drives the stages, keeps the resumable token cursor and reports events.
"""

import json
import os
from pathlib import Path
from queue import Queue
import re
import sys
from threading import Condition, Event, Lock, Thread, local
from time import perf_counter
import traceback

from . import contract
from ..host.encoding import utf8_streams
from ..host.loading import WarmupTimer, model_load, report_model_loads
from ..host.logging_setup import configure, get_logger
from ..options import SAMPLING_DEFAULTS, score_metas
from ..host.triton_debug import install as install_triton_debug

log = get_logger("lm")


# Text that ends a text stage; the music stage ends at an end token.
STOPS = {"plan": ["</think>"], "abc": ["</abc>"], "music": None}
# The plan's fields in the order the model was trained to write them.
PLAN_FIELDS = ("bpm", "caption", "duration", "keyscale", "language", "timesignature")


class Paused(Exception):
    """A session cancelled its active request."""


class Cancel:
    """One job's cancel request, set by the coordinator's control message and read from memory.

    Runtimes call ``exists()`` once per token. ``path`` is the job's cancel key. The C++
    runtime's native program watches that file instead (``touch`` true), so for it the file
    is created once, when the request arrives.
    """

    def __init__(self, path: Path, *, touch: bool = False):
        self.path = path
        self.touch = touch
        self.event = Event()

    def exists(self):
        return self.event.is_set()

    def set(self):
        self.event.set()
        if self.touch:
            self.path.touch()


class _HoldEvent(Event):
    """Event that keeps a paired ``resumed`` event in sync for zero-polling pause waits."""

    def __init__(self, resumed: Event):
        super().__init__()
        self._resumed = resumed

    def set(self):
        self._resumed.clear()
        super().set()

    def clear(self):
        super().clear()
        self._resumed.set()


class Controls:
    """Pause, resume and cancel messages from the coordinator, applied as they arrive.

    ``serve`` reads them from standard input on its own thread while a job runs. A cancel
    names the job by the ``job_id`` it was sent with; one that arrives before its job has
    started waits for it.
    """

    def __init__(self):
        self.resumed = Event()
        self.resumed.set()
        self.hold = _HoldEvent(self.resumed)
        self.lock = Lock()
        self.cancels = {}
        self.early = set()

    def register(self, job: dict, *, touch: bool) -> tuple[str, Cancel]:
        key = job.get("job_id") or job["cancel"]
        cancel = Cancel(Path(job["cancel"]), touch=touch)
        if touch:
            # A file left by an earlier cancel of this song would stop the resumed stage at once.
            cancel.path.unlink(missing_ok=True)
        with self.lock:
            if key in self.early:
                self.early.discard(key)
                cancel.set()
            self.cancels[key] = cancel
        return key, cancel

    def release(self, key: str):
        with self.lock:
            self.cancels.pop(key, None)

    def apply(self, message: dict):
        kind = message["control"]
        if kind == "pause":
            self.hold.set()
        elif kind == "resume":
            self.hold.clear()
        elif kind == "cancel":
            with self.lock:
                cancel = self.cancels.get(message["job_id"])
                if cancel is None:
                    self.early.add(message["job_id"])
                else:
                    cancel.set()
        else:
            raise ValueError(f"Unknown control message: {kind}")


# A long run of one id despite a repetition penalty suggests a stalled sampler (#17).
# Detect the observable pattern without assuming a particular runtime or numeric cause.
REPEAT_LIMIT = 16
# Without a penalty a model may hold one code for a while; only ten seconds of it count.
REPEAT_LIMIT_UNPENALIZED = 10 * contract.MUSIC_TOKEN_RATE_HZ
# How often a song's music stage starts again from before such a run before it fails.
REPEAT_RECOVERIES = 3


def repeat_limit(sampling):
    """The run of one id that stops a music stage with the given sampling settings."""
    return REPEAT_LIMIT if sampling["penalty"] > 1 and sampling["window"] > 0 else REPEAT_LIMIT_UNPENALIZED


class RepeatGuard:
    """Stands between a music stage's runtime and its events: holds back the stage's trailing
    run of one id until another id follows it, and stops the stage once the run is too long.

    Holding the run back keeps it from the DiT, so a stage stopped here leaves no rendered
    audio past ``emitted``, the number of ids the coordinator has. The runtime sees the stop
    as a cancel (``exists()``) and raises ``Paused``; a runtime that does not read it (the
    C++ program watches only the cancel file) finishes the stage and the rest is withheld.
    """

    def __init__(self, cancel, emit, *, limit, first, last, emitted):
        self.cancel, self.send, self.limit = cancel, emit, limit
        self.first, self.last = first, last
        self.emitted = emitted
        self.held = []
        self.tripped = False

    @property
    def path(self):
        return self.cancel.path

    def exists(self):
        return self.tripped or self.cancel.exists()

    def __call__(self, event, **fields):
        if event != "delta":
            self.send(event, **fields)
            return
        if self.tripped:
            return
        release = []
        for token in fields["ids"]:
            if self.held and token != self.held[-1]:
                release += self.held
                self.held = []
            self.held.append(token)
            if len(self.held) >= self.limit:
                self.tripped = True
                break
        self.release(release, fields["stage"])

    def release(self, ids, stage):
        if ids:
            self.emitted += len(ids)
            codes = contract.raw_music_tokens_from_ids(
                ids, music_token_id_offset=self.first, music_token_id_max=self.last
            )
            self.send("delta", stage=stage, ids=ids, music_tokens=codes)

    def flush(self, stage):
        """The stage ended by itself: the run it ended on is music like any other."""
        held, self.held = self.held, []
        self.release(held, stage)

    def rewind(self, state):
        """Cut the stage's state back to what was emitted; return the run's id and length."""
        dropped = state["ids"][self.emitted :]
        del state["ids"][self.emitted :]
        codes = sum(self.first <= token <= self.last for token in dropped)
        if codes:
            del state["music_tokens"][-codes:]
        return self.held[-1], len(self.held)


def completed_abc_prefix(text):
    """Recover only through the last emitted measure separator."""
    header = re.search(r"^K:[^\n]*\n", text, re.M)
    if header is None:
        return ""
    body = text[header.end() :]
    # Comments and quoted chord names can contain bar characters.
    excluded = re.compile(r'^\s*(?:%|[A-Za-z]:).*?$|"[^"\n]*"|%[^\n]*', re.M)
    notation = excluded.sub(lambda match: " " * len(match[0]), body)
    boundary = None
    for match in re.finditer(r"\|(?:\||\]|:)?|:\|", notation):
        boundary = match.end()
    if boundary is None or not re.search(r"[A-Ga-gzZ]", notation[:boundary]):
        return ""
    return text[: header.end() + boundary]


def given_plan_prefix(text, given):
    """Where the plan written so far departs from the given field values.

    ``text`` is the plan as written (``<think>`` onwards), ``given`` maps plan fields to the
    text of their given value. Returns the plan cut at the first given field that is missing
    or written differently, with that field written as given, for the model to go on from;
    None when every given field reads as given.
    """
    fields = [(m.start(), m.group(1), m.group(2).strip()) for m in re.finditer(r"(?m)^([a-z_]+):(.*)$", text)]
    for key in PLAN_FIELDS:
        if key not in given:
            continue
        written = next((f for f in fields if f[1] == key), None)
        if written is not None and written[2] == given[key]:
            continue
        if written is not None:
            cut = written[0]
        else:
            # A missing field goes before the first field that follows it in the plan.
            later = [f[0] for f in fields if f[1] in PLAN_FIELDS and PLAN_FIELDS.index(f[1]) > PLAN_FIELDS.index(key)]
            cut = min(later) if later else text.index("</think>")
        return text[:cut] + f"{key}: {given[key]}\n"
    return None


SCORE_FIELDS = ("bpm", "keyscale", "timesignature")


def plan_following_score(plan, score, given):
    """The plan with the tempo, key and metre its score states, where the request gave none.

    The model writes the plan before the score, and when it chooses these values itself the
    two can disagree (issue #188): a plan in 2 over a score in 4/4, or 176 BPM over Q:1/4=86.
    The music tokens are written after both, the DiT reads the plan's values and the score is
    what is exported, so the score's header decides. A value the request gave stays, since it
    was already written into the plan. Returns None when nothing changes.
    """
    written = contract.parse_cot_metadata(plan)
    followed = plan
    for key, value in score_metas(score).items():
        if key in SCORE_FIELDS and key not in given and str(written.get(key)) != str(value):
            followed = contract.replace_cot_field(followed, key, str(value))
    return None if followed == plan else followed


def completed_metadata(text, parse):
    """Preview only complete YAML fields from the private planning pass."""
    text = text.removeprefix("<think>")
    fields = list(re.finditer(r"(?m)^[a-z][a-z_]*:\s*", text))
    if len(fields) < 2:
        return {}
    try:
        return parse(text[: fields[-1].start()])
    except (ValueError, TypeError):
        return {}


class RowGroup:
    """The stage requests of jobs that run together, gathered for one batched decode at a time.

    Every job runs ``LMStages.run`` in its own thread; its ``sample`` hands a request here
    and waits. Once every job is either waiting or finished, ``next_batch`` gives the
    requests of one stage with the same sampling, which the coordinating thread decodes
    together; the other jobs wait for the next round.
    """

    ORDER = ("plan", "abc", "music")

    def __init__(self, size):
        self.size, self.done, self.waiting = size, 0, []
        self.changed = Condition()

    def decode(self, request):
        """Called by a job's thread: wait until the coordinator has decoded this request."""
        with self.changed:
            request["result"] = None
            self.waiting.append(request)
            self.changed.notify_all()
            while request["result"] is None:
                self.changed.wait()
        if isinstance(request["result"], BaseException):
            raise request["result"]
        return request["result"]

    def finish(self):
        with self.changed:
            self.done += 1
            self.changed.notify_all()

    def next_batch(self):
        """Called by the coordinator: the next requests to decode together, None when all are done."""
        with self.changed:
            while len(self.waiting) + self.done < self.size:
                self.changed.wait()
            if not self.waiting:
                return None
            stage = next(stage for stage in self.ORDER if any(r["stage"] == stage for r in self.waiting))
            key = next(r["sampling"] for r in self.waiting if r["stage"] == stage)
            batch = [r for r in self.waiting if r["stage"] == stage and r["sampling"] == key]
            self.waiting = [r for r in self.waiting if r not in batch]
            return batch

    def deliver(self, batch, results):
        with self.changed:
            for request, result in zip(batch, results):
                request["result"] = result
            self.changed.notify_all()


class LMStages:
    """Stage protocol of one generation.

    A runtime subclass loads the model in ``__init__``, sets ``tokenizer``, the music-token id
    range ``first``/``last``, ``think_id`` and ``weight_precision``, and implements ``sample``.
    ``sampling`` holds the running job's sampling per stage (``options.SAMPLING_DEFAULTS``
    with the request's changes); a runtime reads its stage from it.
    """

    sampling = SAMPLING_DEFAULTS
    # How many jobs a runtime can decode together (``run_group``); 1 runs them one at a time.
    max_batch = 1
    # A runtime whose engine batches requests from several threads by itself (vLLM's AsyncLLM)
    # sets this: a group's jobs then call ``sample`` directly instead of meeting in a RowGroup.
    concurrent_rows = False
    rows = local()  # the RowGroup of the job running on this thread, if any
    # Between the coordinator's "pause" and "resume" messages (a window renders on the same GPU
    # in low-VRAM mode), a runtime that decodes one job at a time (``max_batch`` 1) holds its
    # decode. ``paused_seconds`` counts the stage's holds.
    paused_seconds = 0.0
    # The C++ runtime's native program watches the job's cancel file instead of memory.
    cancel_file_watched = False

    @property
    def controls(self):
        """The coordinator's control messages for this process's jobs, kept in memory."""
        if "_controls" not in self.__dict__:
            self._controls = Controls()
        return self._controls

    def encode(self, text: str) -> list[int]:
        """Serialize prompts with no extra tokenizer wrapper."""
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        """Retain stage delimiters when reading generated model IDs."""
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def sample(self, state: dict, *, seed: int, limit: int, cancel: Cancel, emit):
        """Sample the current stage from ``state["prefix"] + state["ids"]``.

        The runtime appends what it generates to ``state["ids"]`` (and the music codes to
        ``state["music_tokens"]``), reports each addition with ``emit("delta", ...)``, raises ``Paused``
        once ``cancel.exists()``, and returns ``(finish_reason, stop)``.
        """
        raise NotImplementedError

    def close(self):
        """Release what the runtime holds outside this process's memory."""

    def decode_rows(self, requests):
        """Decode the stage requests of a ``RowGroup`` batch together; one result per request."""
        raise NotImplementedError

    def run_group(self, jobs, emit):
        """Run several jobs at once. Each goes through ``run`` exactly as alone, in its own
        thread, and its events carry ``job`` (its index). Their sampling is gathered and
        decoded together on this thread, so every model call stays on one thread. With
        ``concurrent_rows`` each job samples by itself and the runtime's engine batches them."""
        if len({json.dumps(job["options"].get("sampling") or SAMPLING_DEFAULTS, sort_keys=True) for job in jobs}) > 1:
            raise ValueError("Jobs decoded together need the same sampling")
        self.sampling = jobs[0]["options"].get("sampling") or SAMPLING_DEFAULTS
        group, lock = (None if self.concurrent_rows else RowGroup(len(jobs))), Lock()

        def tagged(index):
            def send(event, **values):
                with lock:
                    emit(event, job=index, **values)

            return send

        def work(index, job):
            self.rows.group = group
            self.rows.in_group = True
            send = tagged(index)
            try:
                send("result", **self.run(job, send))
            except Exception as error:
                traceback.print_exc()
                send("error", message=str(error))
            finally:
                if group is not None:
                    group.finish()

        threads = [Thread(target=work, args=(index, job), daemon=True) for index, job in enumerate(jobs)]
        for thread in threads:
            thread.start()
        while group is not None and (batch := group.next_batch()) is not None:
            try:
                results = list(self.decode_rows(batch))
                if len(results) != len(batch):
                    raise RuntimeError(f"Batch decoder returned {len(results)} results for {len(batch)} requests")
                # None is RowGroup's pending marker, not a completed decode.
                results = [
                    RuntimeError("Missing batch decode result") if result is None else result for result in results
                ]
            except Exception as error:
                traceback.print_exc()
                results = [error] * len(batch)
            group.deliver(batch, results)
        for thread in threads:
            thread.join()

    def run(self, job: dict, emit):
        """Run one job while the coordinator's cancel message for it can arrive."""
        key, cancel = self.controls.register(job, touch=self.cancel_file_watched)
        try:
            return self.run_stages(job, cancel, emit)
        finally:
            self.controls.release(key)

    def run_stages(self, job: dict, cancel: Cancel, emit):
        """Drive the plan, optional ABC and optional music tokens while retaining exact checkpoints."""
        o = job["options"]
        # Songs saved before sampling became adjustable carry none: they used the defaults.
        self.sampling = o.get("sampling") or SAMPLING_DEFAULTS
        seed = o["seed"]
        user = contract.prepare_user_prompt(o["caption"], o["lyrics"])
        chat = contract.build_chat_prompt(user + f"\n\n# Reference\nnone\nuse_abc: {str(o['abc']).lower()}")
        state = job.get("state") or {"stage": "plan", "prefix": self.encode(chat), "ids": [], "music_tokens": []}
        # The prompt for every stage after the plan. With plan_caption_prompt the given
        # description stands in for the caption there, so the score and music tokens see
        # only it; the plan itself is still written from the user's caption.
        later_user = user
        if o.get("plan_caption_prompt") and o.get("plan_caption"):
            later_user = contract.prepare_user_prompt(o["plan_caption"], o["lyrics"])
        later_chat = contract.build_chat_prompt(later_user + f"\n\n# Reference\nnone\nuse_abc: {str(o['abc']).lower()}")
        # Recompute on resume as well: older sessions stored the planner's estimate as a limit.
        maximum = o.get("max_duration") or contract.MAX_DURATION_SECONDS
        state["music_limit"] = contract.code_generation_budget(o.get("duration") or maximum)
        state["music_id_range"] = [self.first, self.last]
        self.rows.pause_w0 = bool(
            o.get("streaming", True) and o.get("music", True) and not getattr(self.rows, "in_group", False)
        )
        if "abc_cut" in state:
            # Keep original model IDs. An ABC boundary may fall inside a text token.
            cut = state.pop("abc_cut")
            tokens = state["ids"]
            left, right = 0, len(tokens)
            while left < right:
                mid = (left + right + 1) // 2
                if cut.startswith(self.decode(tokens[:mid])):
                    left = mid
                else:
                    right = mid - 1
            kept = tokens[:left]
            written = self.decode(kept)
            if written != cut:
                # A BPE token can span a barline and the first note of the next bar.
                kept += self.encode(cut[len(written) :])
                if self.decode(kept) != cut:
                    kept = self.encode(cut)
                if self.decode(kept) != cut:
                    raise ValueError("The selected bars cannot be tokenized without loss")
            state["ids"] = kept
            emit("abc_prefix", text=self.decode(state["ids"]))
        emit("checkpoint", state=state)
        # Values the request gives (a cover's score gives tempo, key and metre) are written
        # into the plan as the model writes it, in the plan's field order, so all it writes
        # after a field follows the given value.
        given = {}
        for key in ("bpm", "keyscale", "timesignature", "language"):
            if o.get(key) is not None:
                value = o[key]
                if key == "language":
                    given[key] = contract.plan_language_text(value)
                    continue
                given[key] = str(int(value) if isinstance(value, float) and value.is_integer() else value)
        if o.get("duration"):
            given["duration"] = format(min(o["duration"], maximum), ".15g")
        preview = {}
        preview_lines = 0
        plan_corrections = 0
        generated_tokens = 0
        last_reported = 0.0
        started = perf_counter()
        sampling_active = False
        profiling = o.get("profile_timing", False)
        first_output = None
        first_count = 0

        def stage_event(event, **fields):
            nonlocal preview, preview_lines, generated_tokens, last_reported
            nonlocal first_output, first_count
            if event == "delta":
                # Count accepted model IDs only: no prompt, retained prefix or draft proposals.
                generated_tokens += len(fields.get("ids", ()))
                if profiling and first_output is None and generated_tokens:
                    first_output = perf_counter()
                    first_count = generated_tokens
            if event == "delta" and fields.get("stage") == "plan":
                text = fields.pop("text", "")
                lines = text.count("\n")
                if lines != preview_lines:
                    preview_lines = lines
                    metadata = completed_metadata(text, contract.parse_cot_metadata)
                    if metadata != preview:
                        preview = metadata
                        fields["metadata"] = metadata
            # Measure accepted tokens at the sampler, before the repetition guard
            # buffers the trailing run. The coordinator only sees released tokens.
            if guard is None:
                emit(event, **fields)
            else:
                guard(event, **fields)
            if event == "delta":
                seconds = perf_counter() - started
                if seconds - last_reported >= 0.5:
                    emit("lm_progress", stage=fields["stage"], tokens=generated_tokens, seconds=seconds)
                    last_reported = seconds

        try:
            while True:
                if cancel.exists():
                    raise Paused
                stage = state["stage"]
                if stage == "plan" and not state["ids"] and "bpm" in given:
                    # The tempo is the plan's first field: it is written before the model starts.
                    state["ids"] = self.encode(f"<think>\nbpm: {given['bpm']}\n")
                    emit("checkpoint", state=state)
                started = perf_counter()
                generated_tokens = 0
                first_output = None
                first_count = 0
                last_reported = 0.0
                self.paused_seconds = 0.0
                sampling_active = True
                emit("lm_progress", stage=stage, tokens=0, seconds=0.0)
                limit = {"plan": 1024, "abc": 8192, "music": state.get("music_limit", 0)}[stage]
                log.debug(
                    "stage {}: sampling at most {} tokens from {} in the prefix", stage, limit, len(state["prefix"])
                )
                guard = None
                if stage == "music":
                    guard = RepeatGuard(
                        cancel,
                        emit,
                        limit=repeat_limit(self.sampling["music"]),
                        first=self.first,
                        last=self.last,
                        emitted=len(state["ids"]),
                    )
                recoveries = state.get("repeat_recoveries", 0)
                try:
                    reason, stop = self.sample(
                        state,
                        seed=(
                            contract.cot_retry_seed(seed, state.get("attempt", 0))
                            if stage == "plan"
                            # A music stage started again after a stuck run samples anew.
                            else seed + int(stage == "music") + recoveries
                        ),
                        limit=limit,
                        cancel=guard or cancel,
                        emit=stage_event,
                    )
                except Paused:
                    if guard is not None and not guard.tripped:
                        guard.flush(stage)
                    if guard is not None and guard.tripped and cancel.exists():
                        # Cancelled as the run was found: the song is kept without it.
                        guard.rewind(state)
                    if guard is None or not guard.tripped or cancel.exists():
                        raise
                if guard is not None and guard.tripped:
                    token, count = guard.rewind(state)
                    message = (
                        f"The language model wrote token {token} {count} times in a row after "
                        f"{len(state['ids'])} music-stage tokens"
                    )
                    log.warning("{}", message)
                    if recoveries >= REPEAT_RECOVERIES:
                        raise RuntimeError(
                            f"{message}, {recoveries + 1} times in this song. Restarting the music stage "
                            "did not help; try the staged mode (acemusic service start --staged) or "
                            "another language model precision"
                        )
                    state["repeat_recoveries"] = recoveries + 1
                    emit("warning", message=f"{message}; the music stage goes on from before that run")
                    emit("checkpoint", state=state)
                    continue
                if guard is not None:
                    guard.flush(stage)
                ended = perf_counter()
                # Capture the LM's own clock. The coordinator may still be rendering audio
                # when it reads this packet, especially when several songs share a worker.
                timing = (
                    dict(
                        started_at=started,
                        ended_at=ended,
                        first_output_at=first_output,
                        first_output_tokens=first_count,
                    )
                    if profiling
                    else {}
                )
                emit(
                    "stage_end",
                    stage=stage,
                    reason=reason,
                    seconds=ended - started,
                    tokens=generated_tokens,
                    paused_seconds=round(self.paused_seconds, 3),
                    **timing,
                )
                elapsed = ended - started
                log.debug(
                    "stage {} ended ({}): {} tokens in {:.2f} s ({:.1f} tok/s)",
                    stage,
                    reason,
                    generated_tokens,
                    elapsed,
                    generated_tokens / elapsed if elapsed > 0 else 0.0,
                )
                sampling_active = False
                if stage == "plan":
                    if stop == self.think_id and (not state["ids"] or state["ids"][-1] != self.think_id):
                        state["ids"].append(self.think_id)
                    try:
                        plan, complete = contract.extract_cot(self.decode(state["ids"]))
                        if not complete:
                            raise ValueError("The language model did not close the plan")
                        forced = given_plan_prefix(plan, given)
                        if forced is not None:
                            # Each pass fixes at least one field. A runtime that drops
                            # the supplied prefix must not keep the worker busy forever.
                            plan_corrections += 1
                            if plan_corrections > len(given):
                                raise ValueError("The model did not retain the requested plan fields")
                            state["ids"] = self.encode(forced)
                            emit("checkpoint", state=state)
                            continue
                        if o.get("plan_caption"):
                            # The given description stands in the plan; the music tokens and
                            # the DiT follow it in place of the model's own.
                            plan = contract.replace_cot_caption(plan, o["plan_caption"])
                        meta = contract.parse_cot_metadata(plan)
                        if "duration" in given:
                            # The plan holds the requested length as written; the 30-second floor of
                            # the automatic budget applies only when the model chose the length itself.
                            duration = contract.inferred_duration_seconds(meta, units_per_second=1)
                        else:
                            _, duration = contract.automatic_code_generation_budget(meta, units_per_second=1)
                    except (ValueError, TypeError):
                        attempt = state.get("attempt", 0) + 1
                        if attempt >= 5:
                            raise
                        plan_corrections = 0
                        state.update(ids=[], attempt=attempt)
                        preview_lines = 0
                        if preview:
                            preview = {}
                            emit("metadata_preview", metadata={})
                        emit("checkpoint", state=state)
                        emit("retry", stage="plan", attempt=attempt)
                        continue
                    duration = min(duration, maximum)
                    if duration != contract.inferred_duration_seconds(meta, units_per_second=1):
                        # A plan longer than the song may be is shortened to the maximum.
                        plan = contract.replace_cot_duration(plan, duration, units_per_second=1)
                        meta = contract.parse_cot_metadata(plan)
                    condition = {
                        "caption": meta.get("caption") or o["caption"],
                        "lyrics": o["lyrics"],
                        "duration_seconds": duration,
                        "bpm": meta.get("bpm"),
                        "timesignature": meta.get("timesignature"),
                        "keyscale": meta.get("keyscale"),
                        "vocal_language": meta.get("language"),
                        "caption_source": (
                            "given" if o.get("plan_caption") else "cot" if meta.get("caption") else "user_input"
                        ),
                    }
                    state.update(
                        plan=plan,
                        metadata=meta,
                        condition=condition,
                    )
                    emit("metadata", metadata=meta, condition=condition)
                    if not (o["abc"] or o["music"]):
                        break
                    if o.get("score"):
                        # A cover: the given score stands where the model would write its own, in
                        # the training layout "\n<abc>\n" + score + "\n</abc>".
                        score = o["score"] + "\n</abc>"
                        state["abc_prompt_ids"] = self.encode(later_chat + plan + "\n<abc>\n")
                        state["abc_tokens"] = self.encode(score)
                        state["abc"] = o["score"] + "\n"
                        emit("abc_prefix", text=o["score"])
                        emit("stage_end", stage="abc", reason="given", seconds=0.0)
                        if not o["music"]:
                            break
                        state.update(
                            stage="music", prefix=self.encode(later_chat + plan + "\n<abc>\n" + score + "\n\n"), ids=[]
                        )
                        emit("checkpoint", state=state)
                        continue
                    next_stage = "abc" if o["abc"] else "music"
                    suffix = "\n<abc>\n" if o["abc"] else "\n\n"
                    state.update(stage=next_stage, prefix=self.encode(later_chat + plan + suffix), ids=[])
                elif stage == "abc":
                    score = self.decode(state["ids"])
                    if stop == "</abc>" and "</abc>" in score and not score.endswith("</abc>"):
                        score = score[: score.index("</abc>") + len("</abc>")]
                        state["ids"] = self.encode(score)
                    if stop != "</abc>" or not score.endswith("</abc>"):
                        complete = completed_abc_prefix(score)
                        emit(
                            "warning",
                            message="The score was not closed; complete bars were kept"
                            if complete
                            else "The score has no complete bar",
                        )
                        if not complete:
                            if not o["music"]:
                                raise ValueError("The score has no playable bar")
                            without_abc = contract.build_chat_prompt(later_user + "\n\n# Reference\nnone\nuse_abc: false")
                            state.update(
                                stage="music", prefix=self.encode(without_abc + state["plan"] + "\n\n"), ids=[]
                            )
                            emit("checkpoint", state=state)
                            continue
                        score = complete + "\n</abc>"
                        state["ids"] = self.encode(score)
                        emit("abc_final", text=complete)
                    state["abc"] = score.removesuffix("</abc>")
                    state["abc_prompt_ids"] = state["prefix"]
                    state["abc_tokens"] = state["ids"]
                    followed = plan_following_score(state["plan"], state["abc"], given)
                    if followed is not None:
                        meta = contract.parse_cot_metadata(followed)
                        condition = {**state["condition"], **{key: meta.get(key) for key in SCORE_FIELDS}}
                        state.update(plan=followed, metadata=meta, condition=condition)
                        # The DiT condition prepared from the first plan is encoded again.
                        emit("metadata", metadata=meta, condition=condition, source="score")
                    if not o["music"]:
                        break
                    state.update(
                        stage="music", prefix=self.encode(later_chat + state["plan"] + "\n<abc>\n" + score + "\n\n"), ids=[]
                    )
                else:
                    if not state["music_tokens"]:
                        raise ValueError("The language model emitted no music tokens")
                    break
                emit("checkpoint", state=state)
        except Paused:
            if sampling_active:
                emit("lm_progress", stage=stage, tokens=generated_tokens, seconds=perf_counter() - started)
            emit("checkpoint", state=state)
            return {"status": "paused"}
        state["lm_complete"] = True
        emit("checkpoint", state=state)
        return {"status": "complete", "music_frames": len(state["music_tokens"])}


def serve(load, checkpoint: Path, *, backend: str, apc: bool = False):
    """Run one resident language model: a job per input line, its events as JSON lines.

    ``load`` builds the runtime. It is called after stdout has been handed to stderr, so the
    libraries' own messages stay off the JSON stream.
    """
    # The plan may hold any script; the parent reads this stream as UTF-8 on every platform.
    utf8_streams()
    if os.name == "posix":
        # Redirect C fd 1 to stderr so native runtime messages cannot corrupt JSON lines.
        sys.stdout.flush()
        output = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
        os.dup2(2, 1)
    else:
        output = sys.stdout
    sys.stdout = sys.stderr
    # The worker's stderr is teed to the terminal and kept in the session's lm.log.
    configure(f"lm/{backend}")
    log.debug("language model worker starts: backend {}, checkpoint {}", backend, checkpoint)
    # Opt-in Triton autotune reporting. Set after the stream switch: Triton prints to
    # stdout, which is this worker's diagnostics, never the JSON protocol stream.
    install_triton_debug()

    def emit(event, **values):
        print(json.dumps({"event": event, **values}, ensure_ascii=False), file=output, flush=True)

    with report_model_loads(output, backend):
        if backend == "mlx":
            # MLX reports the target and DSpark separately inside its loaders.
            model = load()
        else:
            # These runtimes initialize the target and optional drafter together.
            with model_load("Language model (including optional drafter)", checkpoint):
                model = load()
    warmup_timer = WarmupTimer(output)
    emit(
        "ready",
        worker="lm",
        apc=apc,
        backend=backend,
        weight_precision=model.weight_precision,
        loop_depth=getattr(model, "loop_depth", 2),
        max_batch=model.max_batch,
    )
    log.debug(
        "language model ready: backend {}, precision {}, batch {}", backend, model.weight_precision, model.max_batch
    )
    # Standard input carries jobs and, while one runs, the coordinator's control messages.
    # A reader thread applies the control messages at once and queues the jobs.
    jobs = Queue()

    def read_input():
        try:
            for line in sys.stdin:
                if not line.strip():
                    continue
                request = json.loads(line)
                if "control" in request:
                    model.controls.apply(request)
                else:
                    jobs.put(request)
        finally:
            jobs.put(None)

    Thread(target=read_input, daemon=True).start()
    try:
        while (request := jobs.get()) is not None:
            if "group" in request:
                # Several jobs at once: their events carry "job"; "group_end" follows the last.
                try:
                    model.run_group(request["group"], emit)
                except Exception as error:
                    traceback.print_exc()
                    emit("error", message=str(error))
                emit("group_end")
                if getattr(model, "dead", False) is True:
                    break
                continue
            try:
                # The target and speculative drafter share one inference operation.
                with warmup_timer.measure("lm", request.pop("_warmup", False)):
                    result = model.run(request, emit)
                emit("result", **result)
            except Exception as error:
                traceback.print_exc()
                emit("error", message=str(error))
            if getattr(model, "dead", False) is True:
                break
    finally:
        # Read before closing: closing the engine marks it as errored too, and an ordinary
        # shutdown must not look like a dead engine.
        dead = getattr(model, "dead", False) is True
        try:
            model.close()
        finally:
            if dead:
                # The engine's process has died, so every later job would fail too. The worker
                # ends after reporting the error: its parent sees the stream close and starts a
                # new worker for the next song instead of sending it to this one. os._exit, as
                # threads the dead engine left behind could keep an ordinary exit waiting.
                log.error("the language model engine stopped; the worker exits")
                output.flush()
                os._exit(1)
