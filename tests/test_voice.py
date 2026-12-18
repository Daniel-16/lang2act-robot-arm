"""Speech as an error channel: WER, the two confusion channels, and the fix."""

from __future__ import annotations

import pytest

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
