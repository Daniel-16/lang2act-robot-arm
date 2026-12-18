#!/usr/bin/env bash
# Run every study that needs a real language model, in order of how much the
# write-up depends on it. Sequential on purpose: local inference already uses
# every core, so two of these at once is slower than one after the other.
#
#   ./scripts/run_studies.sh            # all stages
#   ./scripts/run_studies.sh 1 3        # only stages 1 and 3
#
# Responses are cached on disk (llm_cache/), keyed by model + prompt, so a
# re-run costs nothing for work already done and the script is safe to stop and
# restart. Budget on four CPU cores with a 7B Q4 model is roughly 4-5 minutes
# per planner call; each stage prints its own call count before it starts.
set -uo pipefail
cd "$(dirname "$0")/.."

PY=./.venv/bin/python
MODEL="${LANG2ACT_STUDY_MODEL:-ollama:deepseek-r1:latest}"
OUT=results
LOG=results/studies.log
mkdir -p "$OUT"

export LANG2ACT_LLM_CACHE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"

say() { printf '\n=== %s ===\n' "$*" | tee -a "$LOG"; }
want() { [ "$#" -eq 0 ] && return 0; for s in $STAGES; do [ "$s" = "$1" ] && return 0; done; return 1; }

STAGES="${*:-1 2 3 4 5 6}"
say "studies start $(date -Is) model=$MODEL stages=[$STAGES]"

# -- Stage 1: the headline number ------------------------------------------ #
# The single most important run: the frozen v1 set with a real model. ~30 calls.
if want 1; then
  say "stage 1/6: v1 frozen set, real model, 1 seed (~30 calls)"
  $PY -m lang2act.eval --seeds 1 --llm "$MODEL" \
      --out "$OUT" --run-id v1-deepseek-s1 2>&1 | tee -a "$LOG" | tail -40
fi

# -- Stage 2: does the test set discriminate? ------------------------------- #
# A stratified v2 subset: two commands per category, so every category -- and
# especially the new ones -- gets a real-model number. ~22 calls.
if want 2; then
  say "stage 2/6: v2 stratified subset, real model (~22 calls)"
  IDS=$($PY - <<'EOF'
import yaml, collections
cases = yaml.safe_load(open("eval/commands_v2.yaml"))
seen = collections.defaultdict(int)
out = []
for c in cases:
    if seen[c["category"]] < 2:
        seen[c["category"]] += 1
        out.append("--id " + c["id"])
print(" ".join(out))
EOF
)
  # shellcheck disable=SC2086
  $PY -m lang2act.eval --commands eval/commands_v2.yaml --seeds 1 --llm "$MODEL" \
      $IDS --out "$OUT" --run-id v2-deepseek-subset 2>&1 | tee -a "$LOG" | tail -40
fi

# -- Stage 3: where does the competence live? ------------------------------- #
# The ablation that matters most, on the categories it should bite hardest.
# Full system + three channels cut, over relational and simple commands.
if want 3; then
  say "stage 3/6: ablation study on relational+simple (~4 x 8 calls)"
  for ABL in "" "--ablate no_spatial_facts" "--ablate no_scene" "--ablate shuffled_names"; do
    TAG=$(echo "${ABL:-full}" | tr -d '-' | tr ' ' '_')
    # shellcheck disable=SC2086
    $PY -m lang2act.eval --category relational --category simple --seeds 1 \
        --llm "$MODEL" $ABL --quiet \
        --out "$OUT/ablation-deepseek" --run-id "$TAG" 2>&1 | tee -a "$LOG" | tail -12
  done
fi

# -- Stage 4: how far does a transcription error travel? -------------------- #
# Content vs function channel at matched WER, plus the vocabulary mitigation.
if want 4; then
  say "stage 4/6: voice study on simple commands (~5 x 8 calls)"
  for SPEC in "none" "wer=0.2:content" "wer=0.2:function" "wer=0.4:content"; do
    EXTRA=""
    [ "$SPEC" = "none" ] || EXTRA="--asr $SPEC"
    TAG=$(echo "$SPEC" | tr -d '=:.' )
    # shellcheck disable=SC2086
    $PY -m lang2act.eval --category simple --seeds 1 --llm "$MODEL" $EXTRA --quiet \
        --out "$OUT/voice-deepseek" --run-id "$TAG" 2>&1 | tee -a "$LOG" | tail -10
  done
  # The mitigation, on the channel it is meant to fix.
  $PY -m lang2act.eval --category simple --seeds 1 --llm "$MODEL" \
      --asr "wer=0.4:content" --constrain-vocab --quiet \
      --out "$OUT/voice-deepseek" --run-id "wer04content_vocab" 2>&1 | tee -a "$LOG" | tail -10
fi

# -- Stage 5: perception, with a real planner ------------------------------- #
# Oracle vs vision on the same commands. The perception column is only
# meaningful once something other than the mock is deciding what to do.
if want 5; then
  say "stage 5/6: oracle vs vision, real model (~2 x 8 calls)"
  for PERC in oracle vision; do
    $PY -m lang2act.eval --category simple --category multi --seeds 1 \
        --llm "$MODEL" --perception "$PERC" --quiet \
        --out "$OUT/perception-deepseek" --run-id "$PERC" 2>&1 | tee -a "$LOG" | tail -12
  done
fi

# -- Stage 6: baselines ----------------------------------------------------- #
# cap is one call per episode. saycan is one call per *step*, so it is capped at
# a handful of commands and the subset is reported alongside the number.
if want 6; then
  say "stage 6/6: baselines (cap ~8 calls, openloop ~8, saycan ~15)"
  for B in lang2act cap openloop; do
    $PY -m lang2act.eval --category simple --seeds 1 --llm "$MODEL" \
        --baseline "$B" --quiet \
        --out "$OUT/baselines-deepseek" --run-id "$B" 2>&1 | tee -a "$LOG" | tail -10
  done
  $PY -m lang2act.eval --id simple_01 --id simple_02 --id simple_03 --seeds 1 \
      --llm "$MODEL" --baseline saycan --quiet \
      --out "$OUT/baselines-deepseek" --run-id saycan 2>&1 | tee -a "$LOG" | tail -10
fi

say "studies done $(date -Is)"
