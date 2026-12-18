"""Speech as a measurable noise source upstream of language.

A microphone bolted on so you can talk to the robot is a demo. The question
worth asking is how far an error at the *first* stage propagates: a word error
rate of w in the transcript produces what drop in task success, and are all
transcription errors equally expensive?

They are not, and that is the finding this module exists to measure. The plan
schema validates object names against an enum built from the current scene, so a
transcript that turns "bowl" into "ball" or "red" into "read" destroys the
reference the planner needs; a transcript that turns "the" into "a" costs
nothing. At matched WER those two are very different failures, and knowing which
one dominates tells you where robustness effort belongs.

Two paths, deliberately:

:class:`SyntheticASR`
    A controlled error channel: a phonetic confusion table plus deletions and
    insertions, dialled to a target WER. This is the measuring instrument. Real
    speech cannot be made to sit at exactly 10%, 20% and 30% WER on demand, and
    a curve needs points you choose.

:class:`WhisperASR`
    Real speech, via faster-whisper, over real audio. This validates the
    synthetic channel at whatever WER the audio happens to land on; it is one
    point on a curve, not the curve.

The mitigation is :func:`constrain_to_vocabulary`: snap transcript tokens to the
scene's own object vocabulary -- which the planner already builds per scene --
and measure how much of the loss that recovers. It closes the loop between the
language stack and the scene, and it is the cheapest fix available.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import wave
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .scene import COLOR_SYNONYMS, SceneInfo

_WORD_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, punctuation dropped -- the unit WER counts."""
    return _WORD_RE.findall(text.lower())


# --------------------------------------------------------------------------- #
# Word error rate
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class WERResult:
    """Word error rate plus the edit counts it came from."""

    wer: float
    substitutions: int
    deletions: int
    insertions: int
    reference_words: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    def as_dict(self) -> dict[str, Any]:
        return {
            "wer": round(self.wer, 4),
            "substitutions": self.substitutions,
            "deletions": self.deletions,
            "insertions": self.insertions,
            "reference_words": self.reference_words,
        }


def word_error_rate(reference: str, hypothesis: str) -> WERResult:
    """Standard WER by Levenshtein alignment over words.

    Reported with its edit breakdown because the breakdown is the interesting
    part: a substitution that lands on an object name is a different event from
    a dropped article, and the aggregate rate hides that.
    """
    ref, hyp = tokenize(reference), tokenize(hypothesis)
    n, m = len(ref), len(hyp)
    if n == 0:
        return WERResult(0.0 if m == 0 else 1.0, 0, 0, m, 0)

    # (cost, subs, dels, ins) per cell.
    prev: list[tuple[int, int, int, int]] = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)] + [(0, 0, 0, 0)] * m
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                cur[j] = prev[j - 1]
                continue
            sub = prev[j - 1]
            dele = prev[j]
            ins = cur[j - 1]
            best = min(
                (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                (dele[0] + 1, dele[1], dele[2] + 1, dele[3]),
                (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
                key=lambda t: t[0],
            )
            cur[j] = best
        prev = cur
    cost, subs, dels, ins = prev[m]
    return WERResult(cost / n, subs, dels, ins, n)


# --------------------------------------------------------------------------- #
# The error channel
# --------------------------------------------------------------------------- #

#: Confusions a speech recogniser actually makes on this vocabulary: near
#: homophones, not random letters. "red"/"read" and "bowl"/"ball" are the ones
#: that matter, because they are the words the plan schema validates against.
CONTENT_CONFUSIONS: dict[str, tuple[str, ...]] = {
    "red": ("read", "rad", "rid", "bread"),
    "green": ("grin", "cream", "greene", "screen"),
    "blue": ("blew", "glue", "below", "bloom"),
    "yellow": ("yell", "mellow", "fellow"),
    "purple": ("people", "pupil"),
    "orange": ("arrange", "range"),
    "crimson": ("grimson", "crimpson"),
    "emerald": ("emerol", "immoral"),
    "azure": ("as your", "assure"),
    "scarlet": ("scarlett", "starlet"),
    "cube": ("cue", "tube", "cub", "queue"),
    "cubes": ("cues", "tubes", "cubs"),
    "block": ("black", "blog", "blocked"),
    "blocks": ("blacks", "blogs"),
    "brick": ("break", "brink"),
    "bowl": ("ball", "bowel", "boll", "bull"),
    "dish": ("ditch", "dash"),
    "basin": ("bacon", "basing"),
    "container": ("contain her", "contained"),
    "left": ("lift", "let"),
    "right": ("write", "rite", "bright"),
    "behind": ("be hind", "behind the"),
    "front": ("fund", "fronts"),
    "two": ("to", "too", "true"),
    "three": ("free", "tree"),
    "one": ("won", "none"),
}

#: Function words. Corrupting these raises WER without touching any reference
#: the planner needs, which is exactly the contrast the study is built on.
FUNCTION_CONFUSIONS: dict[str, tuple[str, ...]] = {
    "the": ("a", "de", "da"),
    "in": ("and", "an", "on"),
    "into": ("in to", "onto"),
    "put": ("but", "pat", "putt"),
    "place": ("plays", "plane"),
    "move": ("moved", "mood"),
    "please": ("plead", "pleas"),
    "and": ("an", "end"),
    "to": ("too", "two"),
    "of": ("off", "have"),
    "on": ("in", "own"),
    "then": ("than", "ten"),
    "all": ("al", "awl"),
    "every": ("ever", "avery"),
    "except": ("accept", "expect"),
    "it": ("at", "its"),
    "is": ("as", "his"),
    "can": ("khan", "cane"),
    "you": ("your", "ye"),
}

#: Words an ASR system spuriously inserts (disfluencies and filler).
INSERTIONS = ("uh", "um", "the", "a", "and", "please", "er")

CHANNELS = ("content", "function", "mixed")


@dataclass
class Transcript:
    """What came out of the recogniser, and how wrong it was."""

    reference: str
    text: str
    wer: WERResult
    channel: str = "none"
    target_wer: float = 0.0
    corrected: str = ""
    corrected_wer: WERResult | None = None
    #: Object/colour words that were corrupted -- the expensive kind.
    content_hits: list[str] = field(default_factory=list)
    source: str = "synthetic"

    @property
    def final(self) -> str:
        """The string actually handed to the planner."""
        return self.corrected or self.text

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "source": self.source,
            "channel": self.channel,
            "target_wer": self.target_wer,
            "reference": self.reference,
            "text": self.text,
            "final": self.final,
            "wer": self.wer.as_dict(),
            "content_hits": self.content_hits,
        }
        if self.corrected_wer is not None:
            out["corrected_wer"] = self.corrected_wer.as_dict()
        return out


class ASRChannel:
    """Produces a transcript from a command."""

    name = "abstract"

    def transcribe(self, command: str, *, info: SceneInfo | None = None) -> Transcript:
        raise NotImplementedError


class PerfectASR(ASRChannel):
    """The control condition: typed input, WER 0."""

    name = "perfect"

    def transcribe(self, command: str, *, info: SceneInfo | None = None) -> Transcript:
        return Transcript(command, command, word_error_rate(command, command), source="typed")


class SyntheticASR(ASRChannel):
    """A controlled error channel dialled to a target word error rate.

    Errors are drawn from the confusion tables above rather than sampled over
    the alphabet, so the transcript looks like something a recogniser produced
    and the study measures the right thing. ``channel`` selects which half of
    the vocabulary is allowed to be corrupted:

    ``content``   only object nouns, colours and relations
    ``function``  only articles, prepositions and verbs
    ``mixed``     both, in proportion to how often they occur
    """

    name = "synthetic"

    def __init__(
        self,
        target_wer: float = 0.2,
        *,
        channel: str = "mixed",
        seed: int = 0,
        insertion_rate: float = 0.15,
        deletion_rate: float = 0.15,
    ) -> None:
        if channel not in CHANNELS:
            raise ValueError(f"channel must be one of {CHANNELS}, got {channel!r}")
        self.target_wer = float(target_wer)
        self.channel = channel
        self.seed = seed
        self.insertion_rate = insertion_rate
        self.deletion_rate = deletion_rate

    def _table(self) -> dict[str, tuple[str, ...]]:
        if self.channel == "content":
            return CONTENT_CONFUSIONS
        if self.channel == "function":
            return FUNCTION_CONFUSIONS
        return {**CONTENT_CONFUSIONS, **FUNCTION_CONFUSIONS}

    def transcribe(self, command: str, *, info: SceneInfo | None = None) -> Transcript:
        import random

        rng = random.Random(f"{self.seed}:{command}:{self.channel}:{self.target_wer}")
        words = tokenize(command)
        if not words or self.target_wer <= 0:
            return Transcript(
                command, command, word_error_rate(command, command),
                channel=self.channel, target_wer=self.target_wer,
            )

        table = self._table()
        budget = max(1, round(self.target_wer * len(words)))
        # Only positions the chosen channel can actually corrupt are eligible;
        # if the budget exceeds them, the achieved WER falls short of target,
        # which is reported rather than faked.
        eligible = [i for i, w in enumerate(words) if w in table]
        rng.shuffle(eligible)

        out = list(words)
        hits: list[str] = []
        used = 0
        for i in eligible:
            if used >= budget:
                break
            roll = rng.random()
            word = words[i]
            if roll < self.deletion_rate:
                out[i] = ""
            elif roll < self.deletion_rate + self.insertion_rate:
                out[i] = f"{rng.choice(INSERTIONS)} {word}"
            else:
                out[i] = rng.choice(table[word])
            if word in CONTENT_CONFUSIONS:
                hits.append(word)
            used += 1

        text = " ".join(w for w in out if w)
        return Transcript(
            reference=command,
            text=text,
            wer=word_error_rate(command, text),
            channel=self.channel,
            target_wer=self.target_wer,
            content_hits=hits,
        )


# --------------------------------------------------------------------------- #
# Vocabulary-constrained correction -- the mitigation
# --------------------------------------------------------------------------- #


def scene_vocabulary(info: SceneInfo) -> set[str]:
    """Every word the scene makes meaningful: colours, synonyms, kinds, names.

    The planner already builds an object enum per scene. Reusing it to constrain
    the transcript is free, and it is the obvious thing a deployed system would
    do that a naive pipeline does not.
    """
    vocab: set[str] = set()
    for name in info.names:
        obj = info.objects[name]
        vocab.update(tokenize(name.replace("_", " ")))
        vocab.add(obj.kind)
        vocab.add(obj.color)
        for syn in COLOR_SYNONYMS.get(obj.color, ()):  # crimson, scarlet, ...
            vocab.add(syn)
    vocab.update({"cube", "cubes", "block", "blocks", "brick", "bowl", "dish", "basin",
                  "container", "left", "right", "behind", "front"})
    return {w for w in vocab if w}


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def constrain_to_vocabulary(
    text: str, info: SceneInfo, *, max_edits: int = 2
) -> tuple[str, list[tuple[str, str]]]:
    """Snap out-of-vocabulary tokens to the nearest scene word.

    Returns ``(corrected_text, [(from, to), ...])``. Deliberately conservative:
    a token already in the vocabulary is never touched, and a token with no
    close match is left alone rather than forced onto a wrong referent, because
    inventing a reference is worse than failing to resolve one.
    """
    vocab = scene_vocabulary(info)
    out: list[str] = []
    changes: list[tuple[str, str]] = []
    for token in tokenize(text):
        if token in vocab:
            out.append(token)
            continue
        # Short tokens get a tighter budget: at two edits, "de" is equidistant
        # from "red", "the" and half the vocabulary, and snapping it to any of
        # them invents a referent. Measured harm, not hypothetical -- an early
        # version turned "put de red cube" into "put red red cube".
        budget = 1 if len(token) <= 3 else max_edits
        best, best_d, tied = None, budget + 1, False
        for cand in vocab:
            # A one-letter word is not a typo of a six-letter one.
            if abs(len(cand) - len(token)) > budget:
                continue
            d = _edit_distance(token, cand)
            if d < best_d:
                best, best_d, tied = cand, d, False
            elif d == best_d and cand != best:
                tied = True
        # An ambiguous correction is left alone: failing to resolve a reference
        # is recoverable, inventing the wrong one is not.
        if best is not None and best_d <= budget and not tied:
            out.append(best)
            changes.append((token, best))
        else:
            out.append(token)
    return " ".join(out), changes


# --------------------------------------------------------------------------- #
# Real speech
# --------------------------------------------------------------------------- #


def read_wav_mono16k(path: str | Path) -> np.ndarray:
    """Read a WAV into the float32 mono 16 kHz array Whisper expects.

    Handles 8/16/32-bit PCM, downmixes stereo, and linearly resamples when the
    file is not already at 16 kHz. Linear interpolation is crude for audio, but
    the recorder writes 16 kHz already, so this only runs for files from
    somewhere else and never on the live path.
    """
    with wave.open(str(path), "rb") as wav:
        channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
        raw = wav.readframes(wav.getnframes())

    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(width)
    if dtype is None:
        raise ValueError(f"unsupported WAV sample width: {width} bytes")
    data = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if width == 1:  # 8-bit PCM is unsigned, centred on 128
        data = (data - 128.0) / 128.0
    else:
        data /= float(1 << (8 * width - 1))

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    if rate != 16000 and data.size:
        n = int(round(data.size * 16000 / rate))
        data = np.interp(np.linspace(0, data.size - 1, n),
                         np.arange(data.size), data).astype(np.float32)
    return np.ascontiguousarray(data, dtype=np.float32)


class WhisperASR(ASRChannel):
    """Real transcription via faster-whisper, with optional added noise.

    Not the measuring instrument -- it cannot be asked to sit at a chosen WER --
    but it is what shows the pipeline works on actual audio. Model size is a
    latency/accuracy trade-off worth sweeping on the machine you have; published
    figures vary by an order of magnitude across hardware, so measure, do not
    cite.
    """

    name = "whisper"

    def __init__(self, model_size: str = "tiny", *, compute_type: str = "int8",
                 beam_size: int = 1) -> None:
        self.model_size = model_size
        self.compute_type = compute_type
        self.beam_size = beam_size
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError(
                "real ASR needs `pip install -e '.[voice]'` (faster-whisper)"
            ) from exc
        self._model = WhisperModel(self.model_size, device="cpu",
                                   compute_type=self.compute_type)

    def transcribe_audio(self, path: str | Path) -> str:  # pragma: no cover - needs weights
        self._load()
        # Decode the WAV here rather than handing faster-whisper a path.
        # Its own loader goes through PyAV, and PyAV 19 dropped the
        # `metadata_errors` argument that faster-whisper 1.2 still passes, so
        # the path-based call raises TypeError. The model accepts a float32
        # array directly, and the files involved are 16 kHz mono WAVs we wrote
        # ourselves, which the standard library decodes in a few lines.
        audio = read_wav_mono16k(path)
        segments, _ = self._model.transcribe(audio, beam_size=self.beam_size)
        return " ".join(s.text for s in segments).strip()

    def transcribe(  # pragma: no cover - needs weights
        self, command: str, *, info: SceneInfo | None = None, audio: str | Path | None = None
    ) -> Transcript:
        if audio is None:
            raise ValueError("WhisperASR needs an audio path; use SyntheticASR for text-only")
        text = self.transcribe_audio(audio)
        return Transcript(command, text, word_error_rate(command, text), source="whisper")


def have_tts() -> str | None:
    """Which text-to-speech binary is available, if any."""
    for exe in ("espeak-ng", "espeak", "say", "piper"):
        if shutil.which(exe):
            return exe
    return None


def synthesize(text: str, path: str | Path, *, voice: str = "en",
               rate: int = 160) -> Path | None:  # pragma: no cover - needs a TTS binary
    """Render ``text`` to a 16 kHz mono WAV, or return None if no TTS exists.

    Used to build a spoken version of the frozen command set across several
    voices. Returns None rather than raising so the study degrades to the
    synthetic channel on a machine with no speech stack installed.
    """
    exe = have_tts()
    path = Path(path)
    if exe is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    if exe in ("espeak-ng", "espeak"):
        subprocess.run(
            [exe, "-v", voice, "-s", str(rate), "-w", str(path), text],
            check=True, capture_output=True,
        )
    elif exe == "say":
        subprocess.run([exe, "-o", str(path), "--data-format=LEI16@16000", text],
                       check=True, capture_output=True)
    else:
        return None
    return path if path.exists() else None


def add_noise(src: str | Path, dst: str | Path, snr_db: float) -> Path | None:
    """Mix white noise into a WAV at a given SNR, using sox if present."""
    if shutil.which("sox") is None:  # pragma: no cover - environment dependent
        return None
    src, dst = Path(src), Path(dst)
    with wave.open(str(src)) as w:  # pragma: no cover - needs audio
        frames, rate = w.getnframes(), w.getframerate()
    noise = dst.with_suffix(".noise.wav")
    subprocess.run(
        ["sox", "-n", "-r", str(rate), "-c", "1", str(noise), "synth",
         f"{frames / rate:.3f}", "whitenoise", "vol", f"{10 ** (-snr_db / 20):.5f}"],
        check=True, capture_output=True,
    )
    subprocess.run(["sox", "-m", str(src), str(noise), str(dst)],
                   check=True, capture_output=True)
    noise.unlink(missing_ok=True)
    return dst


# --------------------------------------------------------------------------- #
# Study configuration
# --------------------------------------------------------------------------- #

#: The WER sweep reported in the write-up. 0.0 is the typed-input control.
WER_SWEEP = (0.0, 0.05, 0.10, 0.20, 0.30, 0.40)


def make_asr(spec: str | None = None, *, seed: int = 0) -> ASRChannel:
    """Build an ASR channel from ``none`` | ``wer=0.2[:channel]`` | ``whisper[:size]``."""
    spec = (spec or os.environ.get("LANG2ACT_ASR") or "none").strip().lower()
    if spec in ("none", "", "perfect", "typed"):
        return PerfectASR()
    if spec.startswith("whisper"):
        _, _, size = spec.partition(":")
        return WhisperASR(size or "tiny")
    if spec.startswith("wer"):
        _, _, rest = spec.partition("=")
        value, _, channel = rest.partition(":")
        return SyntheticASR(float(value), channel=channel or "mixed", seed=seed)
    raise ValueError(
        f"unknown ASR spec {spec!r}; use 'none', 'wer=0.2[:content|function|mixed]' "
        "or 'whisper[:size]'"
    )


def summarise_transcripts(transcripts: Iterable[Transcript]) -> dict[str, Any]:
    """Aggregate the speech side of a run for the results table."""
    ts = list(transcripts)
    if not ts:
        return {}
    wers = [t.wer.wer for t in ts]
    corrected = [t.corrected_wer.wer for t in ts if t.corrected_wer is not None]
    return {
        "utterances": len(ts),
        "channel": ts[0].channel,
        "target_wer": ts[0].target_wer,
        "mean_wer": round(sum(wers) / len(wers), 4),
        "mean_wer_after_correction": (
            round(sum(corrected) / len(corrected), 4) if corrected else None
        ),
        "exact_transcripts": sum(1 for t in ts if t.wer.errors == 0),
        "utterances_with_content_errors": sum(1 for t in ts if t.content_hits),
        "substitutions": sum(t.wer.substitutions for t in ts),
        "deletions": sum(t.wer.deletions for t in ts),
        "insertions": sum(t.wer.insertions for t in ts),
    }


# --------------------------------------------------------------------------- #
# Live speech, from an actual microphone
# --------------------------------------------------------------------------- #


def have_recorder() -> str | None:
    """Which capture binary is available, if any."""
    for exe in ("arecord", "parecord", "rec"):
        if shutil.which(exe):
            return exe
    return None


def record(
    path: str | Path,
    *,
    seconds: float | None = None,
    device: str | None = None,
    rate: int = 16000,
) -> Path:
    """Capture mono 16 kHz audio to ``path``.

    16 kHz mono is what Whisper resamples to anyway, so recording at it avoids a
    conversion and keeps the file small. With ``seconds`` the capture is fixed
    length; without it, recording runs until the caller's stdin sees a newline,
    which is the push-to-talk case.

    Returns the path written. Raises RuntimeError if no capture binary exists.
    """
    exe = have_recorder()
    if exe is None:
        raise RuntimeError("no recorder found; install alsa-utils (arecord) or sox (rec)")
    path = Path(path)

    if exe == "arecord":
        cmd = ["arecord", "-q", "-f", "S16_LE", "-r", str(rate), "-c", "1", "-t", "wav"]
        if device:
            cmd += ["-D", device]
        cmd += [str(path)]
    elif exe == "parecord":
        cmd = ["parecord", "--format=s16le", f"--rate={rate}", "--channels=1",
               "--file-format=wav", str(path)]
    else:  # sox's rec
        cmd = ["rec", "-q", "-r", str(rate), "-c", "1", "-b", "16", str(path)]

    if seconds is not None:
        if exe == "arecord":
            cmd += ["-d", str(int(seconds))]
        elif exe == "rec":
            cmd += ["trim", "0", str(seconds)]
        else:
            cmd = cmd[:1] + ["--latency-msec=50"] + cmd[1:]
        subprocess.run(cmd, check=True)
        return path

    proc = subprocess.Popen(cmd)
    try:
        sys.stdin.readline()
    except KeyboardInterrupt:
        pass
    finally:
        # SIGINT, not SIGTERM: the recorders finalise the WAV header on
        # interrupt, and a terminated process leaves a file with a zero-length
        # data chunk that every decoder then reads as silence.
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover - defensive
            proc.kill()
    return path


class MicrophoneASR(ASRChannel):
    """Record from the microphone, then transcribe with Whisper.

    Unlike :class:`SyntheticASR` this cannot be asked to sit at a chosen word
    error rate, so it is a demonstration rather than the measuring instrument.
    It is still worth having: it is the one path that proves the pipeline works
    on real speech rather than on a model of speech.

    When the caller supplies no reference text there is nothing to score the
    transcription against, so the transcript is treated as its own reference and
    WER is 0 by construction. Pass the sentence you intend to read aloud to get
    a real WER against real audio.
    """

    name = "microphone"

    def __init__(
        self,
        model_size: str = "tiny.en",
        *,
        seconds: float | None = None,
        device: str | None = None,
        keep: str | Path | None = None,
        compute_type: str = "int8",
        announce: Callable[[str], None] | None = None,
    ) -> None:
        self.whisper = WhisperASR(model_size, compute_type=compute_type)
        self.seconds = seconds
        self.device = device
        self.keep = Path(keep) if keep else None
        #: Called with "listening" then "transcribing". The recorder gives no
        #: feedback of its own, and a silent terminal during capture is
        #: indistinguishable from a hang, so the caller gets to say something.
        self.announce = announce

    def _say(self, stage: str) -> None:
        if self.announce is not None:
            self.announce(stage)

    def listen(self) -> tuple[str, Path]:
        """Record one utterance and return ``(text, wav_path)``."""
        # Load the model before opening the microphone: the first load pulls
        # weights off disk and takes seconds, and doing it after the prompt
        # would silently swallow the start of the utterance.
        self.whisper._load()
        if self.keep is not None:
            self.keep.parent.mkdir(parents=True, exist_ok=True)
            self._say("listening")
            record(self.keep, seconds=self.seconds, device=self.device)
            self._say("transcribing")
            return self.whisper.transcribe_audio(self.keep), self.keep
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "utterance.wav"
            self._say("listening")
            record(target, seconds=self.seconds, device=self.device)
            self._say("transcribing")
            return self.whisper.transcribe_audio(target), target

    def transcribe(self, command: str = "", *, info: SceneInfo | None = None) -> Transcript:
        text, _ = self.listen()
        reference = command or text
        return Transcript(reference, text, word_error_rate(reference, text),
                          source="microphone")


# --------------------------------------------------------------------------- #
# Vosk: grammar-restricted recognition
# --------------------------------------------------------------------------- #
#
# Whisper is open-vocabulary: it will return the most plausible English
# sentence it can, which for a four-word robot command spoken over a laptop fan
# is often not the one that was said. Vosk takes a grammar -- a closed list of
# words and phrases -- and builds a decoder that *cannot emit anything else*.
# For a scene with three cubes and a bowl that constraint is nearly free
# information, and it is the difference between "put the bread cub in the boll"
# and the command actually being understood.
#
# This is the same idea as `constrain_to_vocabulary`, moved from after the
# recogniser to inside it. Correcting a transcript can only repair what
# survived decoding; constraining the decoder stops the error being made.

#: Everything the planner can act on, beyond the scene's own object names.
#: Kept as single words so the decoder can compose any sentence from them
#: rather than only the phrasings someone thought to list.
COMMAND_WORDS: tuple[str, ...] = (
    # actions
    "put", "place", "pick", "grab", "take", "move", "drop", "release", "lift",
    "set", "stack", "push", "slide", "give", "bring", "tidy", "clear", "gather",
    "collect", "fill", "transfer", "shift", "stow", "deposit", "relocate",
    # objects and qualities
    "cube", "cubes", "block", "blocks", "box", "bowl", "dish", "basin",
    "container", "table", "red", "green", "blue", "yellow", "orange", "purple",
    "one", "ones", "thing", "object", "it", "them",
    # relations and places
    "in", "into", "inside", "on", "onto", "to", "at", "of", "from", "out",
    "off", "up", "down", "left", "right", "front", "behind", "near", "nearest",
    "closest", "farthest", "furthest", "next", "beside", "above", "below",
    "top", "middle", "centre", "center", "side", "corner", "away", "back",
    # quantity, order, negation
    "all", "both", "every", "everything", "each", "any", "some", "no", "not",
    "except", "apart", "other", "another", "two", "three", "four", "first",
    "second", "third", "last", "single", "pair", "couple", "then", "after",
    "before", "and", "but", "also", "again",
    # glue
    "the", "a", "an", "please", "can", "you", "could", "would", "i", "want",
    "need", "me", "my", "is", "are", "that", "this", "there", "here", "with",
)

#: Phrasings worth biasing the decoder toward. Single words already allow any
#: combination; a full phrase makes the common ones more likely to win.
COMMAND_TEMPLATES: tuple[str, ...] = (
    "put the {colour} cube in the bowl",
    "pick up the {colour} cube",
    "put the {colour} cube on the table",
    "put all the cubes in the bowl",
    "put everything in the bowl",
    "tidy up the table",
)


def vosk_model_dir(explicit: str | Path | None = None) -> Path | None:
    """Locate a Vosk model directory, or return None.

    Looks at the explicit argument, then ``LANG2ACT_VOSK_MODEL``, then a few
    conventional places. Models are large and shared between projects, so one
    already on the machine is used rather than downloaded again.
    """
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env = os.environ.get("LANG2ACT_VOSK_MODEL")
    if env:
        candidates.append(Path(env).expanduser())
    for root in (Path.cwd() / "models", Path.home() / ".cache" / "vosk",
                 Path.home() / "Documents" / "ODIN" / "models"):
        if root.is_dir():
            candidates.extend(sorted(root.glob("vosk-model-*")))
    for path in candidates:
        if path.is_dir() and (path / "graph").is_dir():
            return path
    return None


def command_grammar(info: SceneInfo | None = None, extra: Iterable[str] = ()) -> str:
    """The JSON grammar handed to Vosk: scene words plus the command lexicon.

    ``[unk]`` is included deliberately. Without it the decoder must map every
    noise in the room onto some legal command; with it, speech that is not a
    command can come back as unknown and be rejected instead of silently
    becoming an action.
    """
    terms: set[str] = set(COMMAND_WORDS)
    colours: list[str] = []
    if info is not None:
        for name in scene_vocabulary(info):
            terms.update(re.findall(r"[a-z']+", name.lower().replace("_", " ")))
        for obj in getattr(info, "objects", ()) or ():
            colour = getattr(obj, "colour", None) or getattr(obj, "color", None)
            if colour:
                colours.append(str(colour).lower())
    terms.update(w.lower() for e in extra for w in re.findall(r"[a-z']+", e))

    phrases: list[str] = sorted(t for t in terms if t)
    for template in COMMAND_TEMPLATES:
        if "{colour}" in template:
            phrases.extend(template.format(colour=c) for c in (colours or
                           ["red", "green", "blue"]))
        else:
            phrases.append(template)
    phrases.append("[unk]")
    return json.dumps(phrases)


class VoskASR(ASRChannel):
    """Live speech through a grammar-restricted Vosk decoder.

    Endpointing is energy based rather than left to the decoder: after the
    prompt we wait for speech, then end the utterance once the microphone has
    been quiet for ``silence_end_s``. That gives a short, predictable turnaround
    instead of hanging until the recogniser decides someone has stopped talking.
    """

    name = "vosk"

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        device: str | None = None,
        sample_rate: int = 16000,
        block_ms: int = 125,
        energy_threshold: float = 500.0,
        silence_end_s: float = 0.9,
        no_speech_timeout_s: float = 8.0,
        max_s: float = 10.0,
        alternatives: int = 5,
        announce: Callable[[str], None] | None = None,
    ) -> None:
        found = vosk_model_dir(model_dir)
        if found is None:
            raise RuntimeError(
                "no Vosk model found. Set LANG2ACT_VOSK_MODEL to a "
                "vosk-model-* directory, or put one in ./models/."
            )
        self.model_dir = found
        self.device = device
        self.sample_rate = sample_rate
        self.block_frames = max(1, int(sample_rate * block_ms / 1000))
        self.energy_threshold = energy_threshold
        self.silence_end_s = silence_end_s
        self.no_speech_timeout_s = no_speech_timeout_s
        self.max_s = max_s
        self.alternatives = alternatives
        self.announce = announce
        self._model = None

    def _say(self, stage: str) -> None:
        if self.announce is not None:
            self.announce(stage)

    def _load(self):
        if self._model is None:
            from vosk import Model, SetLogLevel

            SetLogLevel(-1)  # the C layer logs model paths to stderr otherwise
            self._model = Model(str(self.model_dir))
        return self._model

    def missing_words(self, phrases: Iterable[str]) -> list[str]:
        """Words in ``phrases`` the model's lexicon does not contain.

        A missing word is dropped from the grammar silently, which makes every
        phrase containing it permanently unrecognisable, so this is worth
        checking rather than discovering later.
        """
        from vosk import KaldiRecognizer

        model = self._load()
        missing, err_fd = [], sys.stderr.fileno()
        sys.stderr.flush()
        saved = os.dup(err_fd)
        try:
            from vosk import SetLogLevel

            SetLogLevel(0)
            words = {w for p in phrases if not p.startswith("[")
                     for w in re.findall(r"[a-z']+", p.lower())}
            for word in sorted(words):
                with tempfile.TemporaryFile() as sink:
                    os.dup2(sink.fileno(), err_fd)
                    try:
                        KaldiRecognizer(model, self.sample_rate,
                                        json.dumps([word, "[unk]"]))
                    finally:
                        sys.stderr.flush()
                        os.dup2(saved, err_fd)
                    sink.seek(0)
                    if b"missing in vocabulary" in sink.read():
                        missing.append(word)
        finally:
            os.close(saved)
            from vosk import SetLogLevel

            SetLogLevel(-1)
        return missing

    def listen(self, info: SceneInfo | None = None) -> str:
        """Record one utterance and return what was said."""
        from vosk import KaldiRecognizer

        model = self._load()
        rec = KaldiRecognizer(model, self.sample_rate, command_grammar(info))
        if self.alternatives > 1:
            rec.SetMaxAlternatives(int(self.alternatives))

        exe = have_recorder()
        if exe != "arecord":
            raise RuntimeError("live Vosk capture needs arecord (alsa-utils)")
        cmd = ["arecord", "-q", "-f", "S16_LE", "-r", str(self.sample_rate),
               "-c", "1", "-t", "raw"]
        if self.device:
            cmd += ["-D", self.device]

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._say("listening")
        started = time.monotonic()
        speech_started: float | None = None
        quiet_since: float | None = None
        try:
            while True:
                block = proc.stdout.read(self.block_frames * 2)
                if not block:
                    break
                now = time.monotonic()
                level = _rms(block)
                loud = level >= self.energy_threshold

                if loud:
                    speech_started = speech_started or now
                    quiet_since = None
                elif speech_started is not None:
                    quiet_since = quiet_since or now

                rec.AcceptWaveform(block)

                if speech_started is None:
                    if now - started > self.no_speech_timeout_s:
                        break
                else:
                    if quiet_since and now - quiet_since >= self.silence_end_s:
                        break
                    if now - speech_started > self.max_s:
                        break
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:  # pragma: no cover - defensive
                proc.kill()
        if speech_started is None:
            return ""
        self._say("transcribing")
        return _best_hypothesis(rec.FinalResult())

    def transcribe(self, command: str = "", *, info: SceneInfo | None = None) -> Transcript:
        text = self.listen(info)
        reference = command or text
        return Transcript(reference, text, word_error_rate(reference, text),
                          source="vosk")


def _rms(block: bytes) -> float:
    """Root-mean-square level of a block of 16-bit mono PCM."""
    if not block:
        return 0.0
    samples = np.frombuffer(block, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0


def _best_hypothesis(payload: str) -> str:
    """The best non-empty text from a Vosk result, N-best or plain.

    Vosk returns ``{"alternatives": [...]}`` when N-best is on and ``{"text":
    ...}`` otherwise; alternatives come ordered by confidence. ``[unk]`` tokens
    are stripped, since they mark audio the grammar refused rather than words.
    """
    try:
        data = json.loads(payload)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return ""
    texts = ([a.get("text", "") for a in data.get("alternatives", [])]
             if "alternatives" in data else [data.get("text", "")])
    for text in texts:
        cleaned = " ".join(w for w in text.split() if w != "[unk]").strip()
        if cleaned:
            return cleaned
    return ""
