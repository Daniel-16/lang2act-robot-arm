# Lang2Act

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25428950.svg)](https://doi.org/10.5281/zenodo.25428950)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](./LICENSE)

**Paper:** [Lang2Act: Attributing Failure in Language-Conditioned Robot Manipulation](https://doi.org/10.5281/zenodo.25428950) (preprint, Zenodo, 2026)

**A simulated Franka Panda arm that takes a spoken or typed command, carries it out, and, crucially, tells you *which layer* got it wrong when it doesn't.**

![Demo reel](./docs/demo-reel.gif)

```
$ lang2act run "put the red cube in the bowl" --viewer

Carried out 5 of 5 steps:
  - move_to(target=red_cube, offset_z=0.15) ok
  - grasp(target=red_cube) ok
  - lift(height=0.15) ok
  - place(target=bowl) ok
  - release() ok
Outcome: success.
```

Language-conditioned manipulation is usually scored with a single aggregate success rate, which does not say whether the **speech**, the **perception**, the **planning** or the **control** broke. Lang2Act is a tabletop benchmark where every one of those four stages is independently instrumented and independently ablatable, so a failure can be attributed to a layer, and an error introduced at one stage can be traced as it propagates into the next.

> **The LLM decides _what_, deterministic code decides _how_, the simulator decides _whether it worked_, and the harness decides _who is to blame_.**

---

## Contents

- [What this measures](#what-this-measures)
- [How it works](#how-it-works)
- [Install](#install)
- [Run it](#run-it)
- [Evaluation](#evaluation)
- [Results](#results)
- [The studies](#the-studies)
- [Repository layout](#repository-layout)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [How to cite](#how-to-cite)
- [License](#license)

---

## What this measures

Three questions, each with a measurable answer:

| | Question | Where it is answered |
| --- | --- | --- |
| **C1** | How far does a **speech** error travel? Does a word error rate of *w* cost the same whichever words it hits? | [`--voice-study`](#c1-how-far-does-a-transcription-error-travel) |
| **C2** | What does replacing oracle state with a **camera** cost, and which perception failure mode dominates? | [`--compare-perception`](#c2-what-does-a-camera-cost) |
| **C3** | Where does the planner's apparent spatial competence actually **live**: in the model, or in the scene description it is handed? | [`--ablation-study`](#c3-where-does-the-competence-live) |

Each is a single ablation axis over a frozen command set, with everything below the planner held bit-identical, so a difference in success is attributable to the thing that changed and nothing else.

---

## How it works

Five layers. Everything above a line can be wrong without breaking anything below it, and each line is a place the harness can cut.

```
     speech  "put the red cube in the bowl"
                         |
   +---------------------v----------------------+
   |  ASR  (optional, and allowed to be wrong)  |   voice.py
   |  a microphone, or a controlled channel     |
   +---------------------+----------------------+
                         |  transcript
   +---------------------v----------------------+
   |  PERCEPTION  oracle | camera                |   perception.py
   |  RGB-D -> detections -> object poses        |
   +---------------------+----------------------+
                         |  believed poses
   +---------------------v----------------------+
   |  DESCRIBER  state -> text                   |   describe.py
   +---------------------+----------------------+
                         |  observation
   +---------------------v----------------------+
   |  PLANNER  (the LLM, allowed to be wrong)    |   planner.py
   +---------------------+----------------------+
                         |  JSON
   +---------------------v----------------------+
   |  VALIDATOR  schema, object enum, limits     |   planner.py
   +---------------------+----------------------+
                         |  validated Plan
   +---------------------v----------------------+
   |  EXECUTOR  verifies every step, retries     |   executor.py
   +---------------------+----------------------+
                         |  skill calls
   +---------------------v----------------------+
   |  SKILLS  move_to grasp lift place release   |   skills.py
   |  each proves its own postcondition          |
   +---------------------+----------------------+
                         |
   +---------------------v----------------------+
   |  ROBOT / SCENE  (MuJoCo, mink IK)           |   robot.py, scene.py
   +--------------------------------------------+
```

**The believed pose is what the arm reaches for.** `Skills._pos` is routed through perception, so a 2 cm pose error makes the fingers close on an edge and the grasp postcondition fails *for real*. Postconditions and goal checks deliberately keep reading ground truth, because the simulator, not the camera, decides whether it worked.

### The plan schema

The planner may only return this shape. Object names are checked against an enum built from the **current** scene, so the model cannot reference a cube that does not exist.

```json
{
  "status": "plan",
  "steps": [
    {"skill": "move_to", "target": "red_cube", "offset_z": 0.15},
    {"skill": "grasp",   "target": "red_cube"},
    {"skill": "lift",    "height": 0.15},
    {"skill": "place",   "target": "bowl"},
    {"skill": "release"}
  ]
}
```

`status` is `plan`, `clarify` (ambiguous: the question is asked, **nothing moves**) or `infeasible` (impossible: the reason is reported, **nothing moves**).

### The skill contract

Each skill returns `{ok, reason}` and proves its own effect from simulator state:

| skill | postcondition checked |
| --- | --- |
| `move_to(target, offset_z)` | TCP within 10 mm of the commanded pose |
| `grasp(target)` | **both** finger pads in contact, jaws not closed on air |
| `lift(height)` | object ≥ 3 cm clear of the table **and** still held |
| `place(target \| relation+reference)` | object horizontally inside the target **and** still held |
| `release()` | object out of the gripper, settled inside the target `place` aimed at |

Failure reasons are a closed vocabulary (`unreachable`, `motion_error`, `grasp_slip`, `object_dropped`, `place_blocked`, `not_in_target`, `object_stuck`, `unknown_object`, `not_graspable`, `already_holding`, `nothing_held`), so failures group.

---

## Install

Python ≥ 3.10, CPU-only Linux or macOS. No GPU needed anywhere.

```bash
git clone https://github.com/Daniel-16/lang2act-robot-arm.git lang2act && cd lang2act
git submodule update --init --depth 1 third_party/mujoco_menagerie

make install          # venv + the package + dev tools
make test             # 199 tests, ~17 s, no GL and no network required
```

Or without touching the host at all:

```bash
docker build -t lang2act . && docker run --rm lang2act
```

Optional extras, none needed to run the evaluation:

```bash
pip install -e ".[video]"      # MP4 writing (a 68 MB wheel; GIFs need nothing)
pip install -e ".[voice]"      # vosk + faster-whisper, for spoken commands
pip install -e ".[vision]"     # an open-vocabulary detector (large weights)
pip install -e ".[anthropic]"  # the Claude SDK
```

> Rendering needs a GL context. `MUJOCO_GL=egl` works headless and is what CI and the container use. Evaluation runs *without* `--viewer` or `--video` and with `--perception oracle` need no GL at all.

---

## Run it

```bash
# Look at a scene, and read exactly what the planner would be told about it
lang2act view --seed 3 --viewer

# Speak a command instead of typing it
lang2act listen --viewer

# One command, planned and executed
lang2act run "put the red cube in the bowl" --viewer
lang2act run "put all the cubes in the bowl"
lang2act run "pick up the cube"                      # asks which one
lang2act run "put the purple cube in the bowl"       # refuses, with a reason

# The frozen evaluation sets
lang2act eval --seeds 3                                   # v1, 30 commands
lang2act eval --commands eval/commands_v2.yaml --seeds 1  # v2, 146 commands
```

### Speaking to it

```bash
pip install -e ".[voice]"          # vosk (default) and faster-whisper
lang2act listen --viewer           # say anything; it stops when you do
lang2act listen --loop             # keep giving commands, new layout each time
```

Say the command. Nothing else is required: no expected text, no wake word.

```
  speech:  vosk (vosk-model-small-en-us-0.15), grammar-restricted
  planner: mock-rules-v1

  [*] Speak now -- I stop when you do
  [*] Transcribing...

  Heard: "put the red cube in the bowl"
  Outcome: success.
```

**Recognition is grammar-restricted, and that is the whole trick.** Vosk is
handed a closed grammar built from this scene's object names plus the command
lexicon, so the decoder *cannot return a word that is not a legal command*. An
open-vocabulary model asked to transcribe four words over a laptop fan will
return the most plausible English sentence, which is how "put the red cube in
the bowl" becomes "put the bread cub in the boll". The constraint costs
nothing, because the scene already defines the vocabulary.

This is the same idea as `--constrain-vocab`, moved from after the recogniser
to inside it: correcting a transcript can only repair what survived decoding,
whereas constraining the decoder stops the error being made at all.

Capture goes through `arecord`, so no Python audio package is needed, and
utterances are ended by silence rather than a fixed window. Everything runs
locally on CPU; nothing is uploaded.

| flag | effect |
| --- | --- |
| `--engine whisper` | open-vocabulary Whisper instead, for comparison |
| `--model DIR` | a specific `vosk-model-*` directory, or a Whisper size |
| `--expect "..."` | score the transcription against what you meant to say, giving a **real WER on real audio** |
| `--constrain-vocab` | also apply the post-hoc correction |
| `--llm ollama:...` | use a real language model instead of the rule-based stand-in |

The Vosk model is found automatically: `LANG2ACT_VOSK_MODEL`, then `./models/`,
`~/.cache/vosk/`, then any already on the machine. These models are large and
shared between projects, so one that is already there is reused.

> Live speech is a demonstration, not the instrument. It cannot be asked to sit
> at a chosen word error rate, which is exactly why [`--voice-study`](#c1-how-far-does-a-transcription-error-travel)
> uses a controlled channel instead.

### Choosing a planner

```bash
export LANG2ACT_LLM=ollama:deepseek-r1:latest    # a local model, no API key
lang2act eval --seeds 1 --llm anthropic:claude-opus-5-5
```

| `--llm` | backend | notes |
| --- | --- | --- |
| `anthropic[:model]` | Claude via the official SDK | structured output, so plans are schema-valid by construction |
| `openai[:model]` | OpenAI chat completions | JSON mode |
| `ollama[:model]` | a local model | no API key, no network. Responses are cached on disk by default, because CPU inference costs minutes per call |
| `mock` *(default)* | a rule-based stand-in | **not a language model**; a control, never a result |

#### About the `mock` planner

`mock` is a deterministic regex stand-in that pattern-matches commands instead of understanding them. It exists so the executor, skills, perception, goal checks and the whole harness can be developed and run with no API key and no network.

**Its success rate is not a language result.** It was written against the same categories it is scored on. Read the mock row as a measurement of the *robot stack* (IK, grasping, placement, verification, goal checks) and nothing else. It is also unusually brittle to word substitution, which makes it a poor proxy in the voice study specifically.

---

## Evaluation

```bash
lang2act eval --seeds 3 --trials 3               # repeats, because sampling is stochastic
lang2act eval --perception vision                # poses from a camera
lang2act eval --ablate no_spatial_facts          # cut one information channel
lang2act eval --asr "wer=0.2:content"            # speech, with controlled errors
lang2act eval --baseline saycan                  # a different planner entirely
lang2act eval --sweep lighting                   # a robustness curve
```

### Two frozen sets

| | commands | categories | why |
| --- | --- | --- | --- |
| `eval/commands.yaml` | 30 | simple, paraphrase, relational, multi, ambiguous, infeasible | **v1.** Frozen, still reported, the comparison point. |
| `eval/commands_v2.yaml` | 146 | the above **plus** long_horizon, negation, counting, ordering, underspecified | **v2.** v1 saturated: the robot stack scores 100% on it, so it can no longer separate one planner from another. |

The v2 additions are chosen to discriminate:

- **long_horizon**: chained sub-tasks, scored CALVIN-style by *sub-tasks completed in sequence*. An all-or-nothing score on a four-step chain mostly measures whether step one worked.
- **negation**: *"everything except the red one"*. Over-inclusion is a failure, not a near miss.
- **counting**: *"two cubes"*. Both "all" and "one" are wrong.
- **ordering**: *"red before green"*, checked against the release order in the episode log.
- **underspecified**: only one referent exists, so asking is over-caution rather than safety. This is the **mirror of `ambiguous`**, and the two together are what separate appropriate caution from refusing to act. No other category in the set can see over-refusal.

Goals are machine-checkable and independent of the executor. Superlatives ("the cube nearest the bowl") resolve against the **starting** layout, so the goal is fixed before the episode runs and cannot drift as the robot moves things. A guard rejects degenerate cases before any run starts.

### Every rate carries an interval

Success rates are binomial proportions over a finite number of episodes, so every one gets a **Wilson score interval**. 30/30 is reported as `100.0% [88.6, 100.0]`, not as certainty. The normal approximation would give `[1.0, 1.0]`, which is the one claim the project must not make. Comparisons between conditions carry a two-proportion test, because at this sample size "is this gap real?" needs asking before anything goes in a write-up.

### Failure attribution

Every failure is assigned to one layer:

- **perception**: the camera lost, moved or invented an object. *In v1 this was 0 by construction*; with `--perception vision` it is real.
- **planner**: a schema-invalid plan, a plan naming the wrong object, the wrong status (executing an ambiguous command, refusing a feasible one), **or every step verifying while the goal went unmet**, which means the plan was wrong.
- **controller**: a good plan the arm failed to carry out.

---

## Results

Reproduce everything in this section that does not need a language model with `make reproduce` (~15 minutes, four cores).

### Phase 1: IK and scripted pick (no LLM, no perception)

| Metric | Result | Gate |
| --- | --- | --- |
| Reachable targets | 100/100 | n/a |
| Mean TCP error | **0.42–0.66 mm** | < 5 mm |
| Max TCP error | **1.27 mm** | < 5 mm |
| Scripted pick, all cubes, seeds 0–4 | **5/5 PASS** | all cubes in the bowl |

Error is end-to-end: the IK solution *and* the servo tracking it. `gravcomp=1` on the arm bodies is what keeps it sub-millimetre; without it the arm sags 6–8 mm.

### Perception accuracy

Colour-threshold detector on a depth-gated workspace volume, front camera, 6 scenes, 18 object estimates:

| Object | Estimates | Mean error | Max error |
| --- | --- | --- | --- |
| `red_cube` | 6 | 6.03 ±0.49 mm | 6.80 mm |
| `green_cube` | 6 | 5.11 ±0.31 mm | 5.52 mm |
| `blue_cube` | 6 | 5.17 ±0.40 mm | 5.95 mm |
| **all** | 18 | **5.44 ±0.30 mm** | **6.80 mm** |

Zero missed and zero hallucinated detections on the clean condition. Regions (the bowl) are static furniture with a known pose and are never scored; claiming detection accuracy for them would be a lie.

### Robustness: the lighting cliff

| `lighting` | Detected | Max pose error | Hallucinated |
| --- | --- | --- | --- |
| 1.00 | 3/3 | 5.4 mm | 0 |
| 0.60 | 3/3 | 5.4 mm | 0 |
| 0.40 | 3/3 | 5.1 mm | 0 |
| 0.25 | 3/3 | 5.7 mm | 0 |
| **0.15** | 3/3 | **209.3 mm** | **5** |
| 0.05 | 0/3 | n/a | 0 |

The interesting row is 0.15: detection does not degrade gracefully, it **hallucinates**: dark pixels desaturate, hue becomes noise, and the detector reports confident nonsense before it reports nothing. A system that trusted detection counts alone would not notice.

> This curve was wrong in the first implementation. The scene is lit by MuJoCo's default *headlight* as well as by light objects, and only the light objects were being dimmed, so every "dark" condition was fully lit and the axis appeared not to matter. Caught by a test that asserted darkness must cost something.

### End-to-end, both sets, `mock` control

| Set | Episodes | Success (95% CI) |
| --- | --- | --- |
| v1, 30 commands × 3 seeds | 90 | **100.0% [95.9, 100.0]** |
| v2, 146 commands × 1 seed | 146 | **30.8% [23.9, 38.7]** |

**This is what "v1 has saturated" looks like**, and it is the justification for v2 in one line. Per-category on v2, the same control scores 100% on `simple`, 0% on `counting`, `negation`, `ordering`, `long_horizon` and `underspecified`.

The `underspecified` row is worth singling out: the scene contains exactly one cube, and the control still answers *"I could not tell which object you mean"*. That is over-refusal, and no category in v1 could detect it.

### With a real model

`ollama:deepseek-r1:latest` (7.6B, Q4_K_M) on four CPU cores. **These runs are still accumulating**, at about 2–4 minutes per episode on this hardware. Run `make studies` to fill them in; results land in `results/` and are resumable, since every response is cached.

The failure mode that has already shown up is the one the layer attribution exists to catch:

```
command:  put the green cube in the bowl
plan:     ... place(relation="in_front_of", reference="bowl") ...
steps:    5/5 verified
goal:     green_cube in_bowl=False          ->  attributed to: planner
```

Every step did exactly what it promised. The plan asked for the cube to be placed *in front of* the bowl rather than *in* it. An aggregate success rate would record this as a failure and tell you nothing; the layer breakdown says the control was fine and the plan was wrong.

---

## The studies

Each is one command, and each writes its own comparison table with intervals and significance tests.

### C1: how far does a transcription error travel?

```bash
lang2act eval --voice-study --category simple
```

Speech enters through a **controlled error channel** rather than a microphone, because a curve needs points you choose and real audio cannot be asked to sit at exactly 10%, 20% and 30% WER. Errors are drawn from a phonetic confusion table (`red`→`read`, `bowl`→`ball`, `cube`→`cub`), split into two deliberately disjoint halves:

- **content**: object nouns, colours, relations. These are the words the plan schema validates against.
- **function**: articles, prepositions, verbs. These raise WER without touching any reference the planner needs.

Comparing the two **at matched WER** is the experiment. `WhisperASR` runs the same pipeline on real audio to validate one point on the curve; it is not the instrument.

The mitigation is **vocabulary-constrained decoding**: snap transcript tokens to the scene's own object enum, which the planner already builds per scene. It refuses ambiguous and short-token matches, because inventing the wrong referent is worse than failing to resolve one.

```
heard:      "put the bread cub in the boll"     (WER 0.43)  -> clarify, task failed
corrected:  "put the red cube in the bowl"                  -> success
```

### C2: what does a camera cost?

```bash
lang2act eval --compare-perception --seeds 3
lang2act eval --sweep lighting          # and depth_noise, rgb_noise, camera_jitter, distractors
```

Perception is **described** once per planning step; poses are **re-rendered whenever the simulator has advanced**, so the arm never reaches for where a cube used to be. That is not closed-loop visual servoing (nothing re-renders mid-trajectory), and the distinction is stated rather than blurred.

The default detector needs no downloads and runs in milliseconds on CPU. An open-vocabulary detector (OWLv2-class, prompted with the command's own nouns) is implemented behind the same interface for machines that can afford the weights and the forward pass.

### C3: where does the competence live?

```bash
lang2act eval --ablation-study --category relational --category simple
```

| flag | cuts | tests |
| --- | --- | --- |
| `--ablate no_spatial_facts` | the precomputed distance and ordering block | whether relational success is the model's or the describer's |
| `--ablate no_coordinates` | numeric poses, keeping qualitative state | whether the model reasons geometrically or lexically |
| `--ablate no_scene` | the entire observation | **language-indispensability**: can it score at all with no scene? |
| `--ablate shuffled_names` | `red_cube` → `object_1`, colour only in prose | whether success is name-matching rather than grounding |
| `--ablate no_validator` | the scene-binding check and the repair round-trip | how often the validator is what saves the run |
| `--ablate no_replan` | the single re-plan | recovery's contribution |

`no_scene` and `shuffled_names` are the two that bite. **If the system still scores well with no scene description at all, the benchmark is measuring layout priors**, and reporting that is a result, not a failure.

> The `mock` control is useless for this study by construction: it reads the command and ignores the observation, so every ablation leaves it unchanged. These flags only mean anything with a real model.

### Baselines

```bash
lang2act eval --baseline-study --category simple
```

| baseline | plan production | cost |
| --- | --- | --- |
| `lang2act` | whole plan as validated JSON, verified, one re-plan | 1 call |
| `saycan` | model scores enumerated candidate skills × an exact simulator affordance, greedily | **1 call per step** |
| `cap` | the model writes Python against the skill API, run in a namespace with no builtins | 1 call |
| `openloop` | no schema repair, no step verification, no re-plan | 1 call |

`openloop` is the honest control for "what most naive LLM-to-robot pipelines actually are", and it isolates how much of the success is owed to the parts that check things rather than to the model. `saycan`'s per-step cost makes it unaffordable on CPU over a full set, so it is run on a named subset and the subset is reported with the number.

---

## Repository layout

```
lang2act/
├── src/lang2act/
│   ├── scene.py        # MjSpec scene builder, seeds, randomisation, state queries
│   ├── robot.py        # IK (mink), min-jerk motion, gripper, contacts, hooks
│   ├── skills.py       # the 5 skills + postcondition checks
│   ├── perception.py   # oracle | camera: RGB-D, detection, pose, perturbations
│   ├── describe.py     # believed state -> text for the planner
│   ├── planner.py      # prompt, plan schema, validation, LLM backends
│   ├── ablate.py       # the six information-channel ablations
│   ├── voice.py        # WER, the error channel, live speech, vocabulary correction
│   ├── baselines.py    # SayCan-style, Code-as-Policies-style, open-loop
│   ├── executor.py     # runs a plan, verifies, retries, re-plans, reports
│   ├── eval.py         # frozen sets, goal checks, sweeps, logs, tables
│   ├── stats.py        # Wilson intervals, two-proportion tests
│   ├── report.py       # every documented number, generated from logged runs
│   └── cli.py          # the `lang2act` command
├── eval/commands.yaml      # v1, frozen
├── eval/commands_v2.yaml   # v2, frozen
├── scripts/                # run_studies.sh, make_demo.py, the phase gates
├── tests/                  # 199 tests, ~17 s
└── docs/ROADMAP.md, docs/WRITEUP.md
```

---

## Design decisions

Each cost time to discover, so it is written down.

- **The scene is built with `MjSpec` in Python, not XML.** `<include>`-ing Menagerie's `panda.xml` breaks its relative mesh paths, and building in code makes per-seed randomisation trivial.
- **IK runs on a robot-only model**, so the solver can never "satisfy" a target by sliding a free-floating cube.
- **IK is solved offline, then tracked.** Physics is never stepped inside the IK loop, which keeps motion deterministic given a seed.
- **`gravcomp=1` on the arm bodies.** Without it the arm sags 6–8 mm below its IK target.
- **Perception gates on a known workspace volume before segmenting.** MuJoCo's skybox is blue and its floor is grey-blue; without the depth gate both segment as "a blue cube". Back-projecting every pixel once is cheaper than reasoning about the background per blob.
- **Perceived poses drive commands; ground truth judges outcomes.** `Skills._pos` is the single chokepoint for the former, `Skills._truth_pos` for the latter.
- **The oracle exposes *no* pose source**, so skills read live simulator state. A snapshot is wrong even for the oracle: after the first cube is placed, the second placement needs to know where the first actually ended up. *(This was a real regression: it turned multi-object placement from 100% to 0%.)*
- **`+y` is the robot's left, `+x` is away from the base, `z = 0` is the table top.** Stated in the prompt and used by every relational goal check.

---

## Limitations

- **No real hardware, no ROS, no sim-to-real.** Contact parameters are tuned for a stable sim, not matched to a real Panda. This project makes an instrumentation and evaluation claim, which does not need hardware to be valid; it makes no policy-learning or transfer claim, which would.
- **The default detector is calibrated to the scene's known colours.** It is a deliberate choice (zero downloads, milliseconds on CPU, and it degrades measurably), but it is not open-vocabulary recognition. The OWLv2 path exists for machines that can run it.
- **Perception is not closed-loop.** Poses refresh when the simulator advances, not during a trajectory.
- **The spoken set is synthetic by default.** The controlled channel is the measuring instrument; real-audio numbers depend entirely on hardware, so they are measured, never cited.
- **No learned policies.** Everything below the planner is scripted.
- **Collision avoidance is not planned.** Motions are straight joint-space interpolations at a fixed carry height; the tracking check catches clipping as `motion_error` rather than preventing it.
- **`place` relations are fixed 12 cm offsets.** "Left of" means 12 cm in `+y`, not "adjacent and aligned".
- **The workspace is small**, roughly `x ∈ [0.34, 0.62]`, `y ∈ [-0.32, 0.32]`.
- **The headline language numbers depend on which model plans**, and on this hardware a 7B local model is what is affordable. Latency and cost are reported per condition so the trade-off is visible.

---

## Troubleshooting

**OpenGL error from the viewer, `--video`, or `--perception vision`.** Rendering needs a GL context. `MUJOCO_GL=egl` works headless. Oracle-perception evaluation needs no GL at all.

**`mink` cannot find a QP solver.** `pip install qpsolvers[daqp]`.

**`FileNotFoundError` for `panda.xml`.** `git submodule update --init --depth 1 third_party/mujoco_menagerie`.

**Local model calls take minutes.** Expected on CPU: a 7B Q4 model on four cores runs well under one token per second. Responses are cached on disk (`llm_cache/`) by default for Ollama, so re-runs are free and `scripts/run_studies.sh` is safe to stop and restart.

**Planning fails with `no JSON object found`.** The model replied in prose. Reasoning models' `<think>` blocks are stripped before extraction; the planner re-prompts once with the validation error, and a still-invalid plan is logged as `invalid_plan` with the raw text in `plan_attempts`.

---

## How to cite

The preprint is archived on Zenodo with a permanent DOI:

> Oloruntoba, D. (2026). *Lang2Act: Attributing Failure in Language-Conditioned
> Robot Manipulation*. Zenodo. [10.5281/zenodo.25428950](https://doi.org/10.5281/zenodo.25428950)

```bibtex
@misc{oloruntoba2026lang2act,
  author    = {Oloruntoba, Daniel},
  title     = {Lang2Act: Attributing Failure in Language-Conditioned Robot Manipulation},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25428950},
  url       = {https://doi.org/10.5281/zenodo.25428950}
}
```

The LaTeX source for the paper is in [`paper/`](./paper), and `make paper`
rebuilds the PDF.

---

## License

Apache 2.0; see [LICENSE](./LICENSE). The Franka Panda model is from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and carries its own license. The preprint itself is CC BY 4.0, as deposited on Zenodo.
