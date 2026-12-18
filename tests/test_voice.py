"""Speech as an error channel: WER, the two confusion channels, and the fix."""

from __future__ import annotations

import numpy as np
import pytest

from lang2act import voice
from lang2act.robot import Robot
from lang2act.scene import SceneConfig
from lang2act.voice import (
    CONTENT_CONFUSIONS,
    FUNCTION_CONFUSIONS,
    WER_SWEEP,
    PerfectASR,
    SyntheticASR,
    constrain_to_vocabulary,
    make_asr,
    scene_vocabulary,
    summarise_transcripts,
    tokenize,
    word_error_rate,
)


@pytest.fixture(scope="module")
def info():
    r = Robot.from_config(SceneConfig(seed=1))
    out = r.info
    r.close()
    return out


# --------------------------------------------------------------------------- #
# Word error rate
# --------------------------------------------------------------------------- #


def test_identical_strings_have_zero_wer():
    r = word_error_rate("put the red cube in the bowl", "put the red cube in the bowl")
    assert r.wer == 0.0 and r.errors == 0


def test_punctuation_and_case_are_not_errors():
    assert word_error_rate("Put the red cube.", "put the red cube").wer == 0.0


def test_wer_counts_each_edit_type_separately():
    # one substitution
    r = word_error_rate("put the red cube", "put the read cube")
    assert (r.substitutions, r.deletions, r.insertions) == (1, 0, 0)
    assert r.wer == pytest.approx(0.25)
    # one deletion
    r = word_error_rate("put the red cube", "put the cube")
    assert (r.substitutions, r.deletions, r.insertions) == (0, 1, 0)
    # one insertion
    r = word_error_rate("put the red cube", "put the uh red cube")
    assert (r.substitutions, r.deletions, r.insertions) == (0, 0, 1)


def test_wer_of_an_empty_hypothesis_is_total_loss():
    assert word_error_rate("put the red cube", "").wer == pytest.approx(1.0)


def test_wer_against_an_empty_reference():
    assert word_error_rate("", "").wer == 0.0
    assert word_error_rate("", "noise").wer == 1.0


def test_tokenize_keeps_apostrophes_and_digits():
    assert tokenize("don't put 2 cubes!") == ["don't", "put", "2", "cubes"]


# --------------------------------------------------------------------------- #
# The synthetic channel
# --------------------------------------------------------------------------- #


def test_perfect_asr_is_the_control():
    t = PerfectASR().transcribe("put the red cube in the bowl")
    assert t.text == t.reference and t.wer.wer == 0.0


def test_zero_target_wer_leaves_the_command_untouched():
    t = SyntheticASR(0.0).transcribe("put the red cube in the bowl")
    assert t.text == "put the red cube in the bowl"


def test_synthetic_channel_is_deterministic_in_its_seed():
    a = SyntheticASR(0.3, seed=7).transcribe("put the red cube in the bowl")
    b = SyntheticASR(0.3, seed=7).transcribe("put the red cube in the bowl")
    assert a.text == b.text


def test_different_seeds_give_different_corruptions():
    texts = {
        SyntheticASR(0.4, seed=s).transcribe("put the red cube in the bowl").text
        for s in range(8)
    }
    assert len(texts) > 1


def test_higher_target_wer_corrupts_more():
    cmd = "put the red cube in the bowl before the green one"
    low = SyntheticASR(0.1, seed=1).transcribe(cmd).wer.wer
    high = SyntheticASR(0.5, seed=1).transcribe(cmd).wer.wer
    assert high > low


def test_content_channel_only_touches_content_words():
    """The whole study rests on these two channels being genuinely disjoint."""
    cmd = "put the red cube in the bowl"
    t = SyntheticASR(0.6, channel="content", seed=3).transcribe(cmd)
    changed = set(tokenize(cmd)) - set(tokenize(t.text))
    assert changed, "nothing was corrupted at all"
    assert changed <= set(CONTENT_CONFUSIONS)


def test_function_channel_only_touches_function_words():
    cmd = "put the red cube in the bowl"
    t = SyntheticASR(0.6, channel="function", seed=3).transcribe(cmd)
    changed = set(tokenize(cmd)) - set(tokenize(t.text))
    assert changed, "nothing was corrupted at all"
    assert changed <= set(FUNCTION_CONFUSIONS)
    assert not t.content_hits


def test_content_hits_are_recorded_for_the_content_channel():
    t = SyntheticASR(0.6, channel="content", seed=5).transcribe(
        "put the red cube in the bowl"
    )
    assert t.content_hits


def test_unknown_channel_is_rejected():
    with pytest.raises(ValueError, match="channel must be one of"):
        SyntheticASR(0.2, channel="nonsense")


def test_wer_sweep_starts_at_the_control():
    assert WER_SWEEP[0] == 0.0
    assert all(b > a for a, b in zip(WER_SWEEP, WER_SWEEP[1:], strict=False))


# --------------------------------------------------------------------------- #
# Vocabulary-constrained decoding -- the mitigation
# --------------------------------------------------------------------------- #


def test_scene_vocabulary_contains_the_colours_and_their_synonyms(info):
    vocab = scene_vocabulary(info)
    assert {"red", "green", "blue", "cube", "bowl"} <= vocab
    assert "crimson" in vocab  # a colour synonym the command set actually uses


def test_correction_recovers_homophone_substitutions(info):
    fixed, changes = constrain_to_vocabulary("put the bread cub in the boll", info)
    assert fixed == "put the red cube in the bowl"
    assert ("boll", "bowl") in changes


def test_correction_leaves_a_clean_transcript_alone(info):
    text = "put the red cube in the bowl"
    fixed, changes = constrain_to_vocabulary(text, info)
    assert fixed == text and changes == []


def test_correction_refuses_ambiguous_short_tokens(info):
    """Regression guard: an earlier version turned "de" into "red".

    At two edits a two-letter token is equidistant from half the vocabulary, and
    snapping it anyway invents a referent. Failing to resolve a reference is
    recoverable; inventing the wrong one is not.
    """
    fixed, changes = constrain_to_vocabulary("put de red cube in the bowl", info)
    assert "de" in fixed
    assert all(frm != "de" for frm, _ in changes)


def test_correction_never_invents_a_referent_from_an_unrelated_word(info):
    fixed, _ = constrain_to_vocabulary("telephone the red cube", info)
    assert "telephone" in fixed


# --------------------------------------------------------------------------- #
# Factory and aggregation
# --------------------------------------------------------------------------- #


def test_make_asr_parses_every_documented_spec():
    assert isinstance(make_asr("none"), PerfectASR)
    ch = make_asr("wer=0.25:content")
    assert isinstance(ch, SyntheticASR)
    assert ch.target_wer == 0.25 and ch.channel == "content"
    assert make_asr("wer=0.1").channel == "mixed"


def test_unknown_asr_spec_is_rejected():
    with pytest.raises(ValueError, match="unknown ASR spec"):
        make_asr("morse-code")


def test_summarise_transcripts_reports_the_measured_rate():
    ts = [
        SyntheticASR(0.3, channel="content", seed=s).transcribe(
            "put the red cube in the bowl"
        )
        for s in range(6)
    ]
    out = summarise_transcripts(ts)
    assert out["utterances"] == 6
    assert out["channel"] == "content"
    assert 0.0 < out["mean_wer"] <= 1.0


def test_summarise_of_nothing_is_empty():
    assert summarise_transcripts([]) == {}


# --------------------------------------------------------------------------- #
# WAV decoding for live speech
# --------------------------------------------------------------------------- #


def _write_wav(path, samples, rate=16000, channels=1, width=2):
    import wave

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())
    return path


def test_read_wav_returns_normalised_float32(tmp_path):
    peak = np.array([0, 16384, -16384, 32767], dtype=np.int16)
    out = voice.read_wav_mono16k(_write_wav(tmp_path / "a.wav", peak))
    assert out.dtype == np.float32
    # Normalised into [-1, 1], not left as raw integer counts.
    assert np.all(np.abs(out) <= 1.0)
    assert out[1] == pytest.approx(0.5, abs=1e-4)


def test_read_wav_downmixes_stereo(tmp_path):
    # Left and right are opposite, so a correct downmix is silence; taking one
    # channel or interleaving both would not be.
    stereo = np.array([8000, -8000, 8000, -8000], dtype=np.int16)
    out = voice.read_wav_mono16k(_write_wav(tmp_path / "s.wav", stereo, channels=2))
    assert out.size == 2
    assert np.allclose(out, 0.0, atol=1e-6)


def test_read_wav_resamples_to_16k(tmp_path):
    # One second at 8 kHz must come back as one second at 16 kHz. Whisper
    # assumes 16 kHz and silently mistimes everything if handed another rate.
    eight_k = np.zeros(8000, dtype=np.int16)
    out = voice.read_wav_mono16k(_write_wav(tmp_path / "r.wav", eight_k, rate=8000))
    assert out.size == pytest.approx(16000, rel=0.01)


def test_read_wav_rejects_unsupported_width(tmp_path):
    import wave

    path = tmp_path / "w.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(3)  # 24-bit, which numpy has no scalar type for
        wav.setframerate(16000)
        wav.writeframes(b"\x00" * 30)
    with pytest.raises(ValueError, match="sample width"):
        voice.read_wav_mono16k(path)


def test_microphone_asr_scores_against_the_expected_sentence(monkeypatch, tmp_path):
    """With a reference, WER is real; without one, the transcript is its own."""
    asr = voice.MicrophoneASR()
    monkeypatch.setattr(asr, "listen", lambda: ("put the red cub in the bowl", tmp_path))

    scored = asr.transcribe("put the red cube in the bowl")
    assert scored.source == "microphone"
    assert scored.wer.wer > 0

    blind = asr.transcribe()
    assert blind.wer.wer == 0.0
    assert blind.reference == blind.text


# --------------------------------------------------------------------------- #
# Grammar-restricted recognition
# --------------------------------------------------------------------------- #


def test_grammar_is_valid_json_and_carries_the_unknown_token():
    import json

    grammar = json.loads(voice.command_grammar())
    assert isinstance(grammar, list)
    # Without [unk] the decoder must map every noise onto a legal command,
    # so unrecognised speech silently becomes an action.
    assert "[unk]" in grammar
    for word in ("put", "cube", "bowl", "left", "all", "except"):
        assert word in grammar


def test_grammar_includes_the_scene_object_words():
    robot = Robot.from_config(SceneConfig(seed=3))
    grammar = voice.command_grammar(robot.info)
    for word in ("red", "green", "blue", "cube", "bowl"):
        assert word in grammar


def test_best_hypothesis_prefers_a_real_command_over_unknown():
    import json

    payload = json.dumps({"alternatives": [
        {"text": "[unk]"},
        {"text": "put the red cube in the bowl"},
    ]})
    # The top hypothesis is pure [unk]; falling back to the next one is the
    # whole reason N-best is switched on.
    assert voice._best_hypothesis(payload) == "put the red cube in the bowl"


def test_best_hypothesis_handles_plain_results_and_junk():
    import json

    assert voice._best_hypothesis(json.dumps({"text": "pick up the cube"})) == "pick up the cube"
    assert voice._best_hypothesis(json.dumps({"text": ""})) == ""
    assert voice._best_hypothesis("not json at all") == ""


def test_best_hypothesis_strips_unknown_tokens_from_a_partial_match():
    import json

    payload = json.dumps({"text": "put the [unk] cube in the bowl"})
    assert voice._best_hypothesis(payload) == "put the cube in the bowl"


def test_rms_separates_silence_from_speech():
    quiet = np.zeros(1600, dtype=np.int16).tobytes()
    loud = (np.ones(1600, dtype=np.int16) * 6000).tobytes()
    assert voice._rms(quiet) == 0.0
    assert voice._rms(loud) == pytest.approx(6000, rel=0.01)
    assert voice._rms(b"") == 0.0


def test_vosk_model_discovery_prefers_an_explicit_path(tmp_path, monkeypatch):
    monkeypatch.delenv("LANG2ACT_VOSK_MODEL", raising=False)
    fake = tmp_path / "vosk-model-small-en-us-0.15"
    (fake / "graph").mkdir(parents=True)
    assert voice.vosk_model_dir(fake) == fake
    # A directory without graph/ is not a model, however it is named.
    bare = tmp_path / "vosk-model-broken"
    bare.mkdir()
    assert voice.vosk_model_dir(bare) != bare
