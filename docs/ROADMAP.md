# Lang2Act — Roadmap to a research-grade project

**Goal:** turn Lang2Act from a well-built hobby project into something a graduate admissions
committee reads as *research*, without access to physical hardware.

**Date:** 2026-12-16 · **Status at time of writing:** Phases 1–5 complete, Phase 6 outstanding.

> ## Status update — 2026-12-18
>
> Phases 7–14 are **built, tested and committed**. What this document proposed now exists:
>
> | Phase | State | Where |
> | --- | --- | --- |
> | 7 — Real numbers, trials, Wilson intervals | ✅ built | `stats.py`, `eval.py --trials` |
> | 8 — Ablations | ✅ built, 6 axes | `ablate.py`, `--ablation-study` |
> | 9 — Perception | ✅ built, 5.44 ± 0.30 mm | `perception.py`, `--perception vision` |
> | 10 — Voice | ✅ built | `voice.py`, `--voice-study` |
> | 11 — Test set v2 | ✅ 146 commands, 5 new categories | `eval/commands_v2.yaml` |
> | 12 — Baselines | ✅ SayCan / CaP / open-loop | `baselines.py`, `--baseline-study` |
> | 13 — Reproducibility | ✅ CI, Docker, Makefile, lockfile | `.github/`, `Dockerfile`, `Makefile` |
> | 14 — Dissemination | ✅ write-up, project page, demo reel | `docs/WRITEUP.md`, `docs/index.html` |
>
> Tests went 90 → 187. The one thing the plan assumed that turned out false:
> **a local 7B model on four CPU cores costs 2–7 minutes per planning call**, so
> the language-model sweeps run as a background, cached, resumable job
> (`make studies`) rather than inside a single sitting. Everything that does not
> need a model reproduces in ~15 minutes via `make reproduce`.
>
> Three defects found while building are recorded in
> [WRITEUP.md §6](./WRITEUP.md#6-what-went-wrong-while-building-this); each
> would have produced a number that flattered the system.

---

## Contents

- [Part 1 — What the project actually does today](#part-1--what-the-project-actually-does-today)
- [Part 2 — What would make it count as research](#part-2--what-would-make-it-count-as-research)
- [Part 3 — The repositioning](#part-3--the-repositioning)
- [Part 4 — The plan](#part-4--the-plan)
- [Part 5 — Schedule and sequencing](#part-5--schedule-and-sequencing)
- [Part 6 — Risks and honest limits](#part-6--risks-and-honest-limits)

---

## Part 1 — What the project actually does today

An audit of the 4,700 lines in `src/`, `tests/` and `eval/`, not of the README's claims.

### Capabilities that are real and working

| Area | What exists | Evidence |
| --- | --- | --- |
| **Simulated robot** | Franka Panda (MuJoCo Menagerie) on a tabletop, built programmatically with `MjSpec` (`scene.py`, 507 lines). Per-seed randomised layout of 3 cubes + a static bowl. Deterministic in the seed. | `lang2act view --seed N` |
| **Kinematics** | Differential IK via `mink` solved offline against a robot-only model, then tracked with min-jerk interpolation through position actuators. Gravity compensation on arm bodies. | Mean TCP error 0.42–0.66 mm, max 1.27 mm over 100 targets |
| **Skills** | 5 skills — `move_to`, `grasp`, `lift`, `place`, `release` — each returning `{ok, reason}` and **proving its own postcondition from simulator state** (finger-pad contact pairs, clearance height, horizontal containment). | `skills.py`, 461 lines; `tests/test_skills.py` |
| **Failure vocabulary** | 11 closed failure reasons (`grasp_slip`, `unreachable`, `place_blocked`, …) so failures are groupable rather than free text. | `skills.py` |
| **Perception stand-in** | `describe.py` turns sim state into prompt text, including precomputed *spatial facts* (distance ranking to the bowl, left→right ordering, far→near ordering). | 113 lines |
| **Planner** | LLM → strict JSON plan. Pydantic schema, object names validated against an enum built from the **current** scene, one repair round-trip on validation failure. Three statuses: `plan` / `clarify` / `infeasible`. | `planner.py`, 799 lines |
| **Model backends** | Anthropic (structured output), OpenAI (JSON mode), Ollama (local), plus a disk cache and a regex `mock`. All behind one `LLMBackend` interface. | `planner.py` |
| **Executor** | Runs a validated plan, verifies each step, retries slipped grasps twice (re-reading the cube's pose), re-plans exactly once from actual state including what is held. | `executor.py`, 363 lines |
| **Evaluation** | 30 commands × 3 seeds, **frozen before prompt tuning**, in 6 categories including *ambiguous* (must ask, must not move) and *infeasible* (must refuse, must not move). Machine-checkable goals resolved against the **initial** layout. Degenerate-goal guard. | `eval/commands.yaml`, `eval.py` 478 lines |
| **Failure attribution** | Every failure assigned to `planner` / `controller` / `perception`. | `eval.py` |
| **Logging** | Per-episode JSON: command, seed, scene text, raw model output, parsed plan, every step result, retries, final state, outcome, wall time, tokens. Aggregated into `summary.json` + `summary.md`. | `results/` |
| **Tests** | ~90 tests across 7 files, runs in ~10 s, no GL or network required. | `pytest` |
| **Output** | Live MuJoCo viewer and MP4 recording from a fixed camera. | `--viewer`, `--video` |

### The honest gaps

1. **No headline result from a real model.** The only number in the README — 90/90, 100% — comes from
   the `mock` regex planner, which was written against the same categories it is scored on. The README
   says this plainly, which is to its credit, but it means **the project currently reports no
   language-understanding result at all.**
2. **No perception.** Poses come from the simulator. The `perception` failure column is 0 *by
   construction* — the describer and the goal checker read the same state, so they cannot disagree.
3. **No voice.** Input is typed.
4. **No baselines.** Nothing to compare against — no published method, no second model, no ablation.
5. **No statistical power.** 90 episodes with no confidence intervals and a single trial per
   (command, seed) pair. A 3-point difference between two models would be unmeasurable.
6. **No ablations.** The *spatial facts* block in `describe.py` is explicitly credited with lifting the
   relational category "from coin-flip to reliable" — and that claim is never measured.
7. **No collision avoidance, no learned components, rigid objects only, small workspace.**
8. **Project hygiene:** 7 commits, no CI, no container, no pinned environment, no project page,
   no write-up. `.pytest_cache/` is committed.

### Verdict

The *engineering* is already at or above the level of a decent workshop paper's codebase: the layering,
the postcondition contracts, the frozen test set and the three-way failure attribution are design
decisions that most student projects don't make. What is missing is **the experiment**. Right now it is
an instrument with no measurements taken.

---

## Part 2 — What would make it count as research

### What admissions committees actually look for

From program pages, lab "join us" postings and admissions guidance: for an MSc, two or three deeply
documented projects with a clear problem, role and result beat a long list; lab postings explicitly
prioritise candidates with demonstrable code portfolios. For a PhD, that must be paired with
**research-shaped** evidence — a reproduction, a study with results, or a measured finding — and
tailored to a specific lab's agenda. "Depth beats volume" and "an engineering journey, not a project
title" recur.

Translated into concrete tests this project must pass:

1. **Does it produce a finding?** A sentence of the form "X happens, and here is the number." Not
   "I built a system."
2. **Is the finding falsifiable and reproducible?** One command, pinned environment, released logs.
3. **Is it compared to something?** Prior method, second model, or an ablated version of itself.
4. **Does it measure its own uncertainty?** Seeds, trials, intervals.
5. **Does it say what it can't do?** This repo already does this unusually well.

### What the field currently cares about (and the opening it leaves)

A 2026 evaluation-centric survey calls this out directly as **the evaluation bottleneck** of
vision-language-action models. The specifics matter because they are exactly where Lang2Act is strong:

- **Benchmark saturation.** Recent models cluster above **98% on LIBERO**, which has largely destroyed
  its discriminative power. New benchmarks are being published specifically to recover it
  (LIBERO-PRO on memorisation, LIBERO-Plus perturbing seven factors, LIBERO-VIFO on visual-cue
  following, LIBERO-MOR on multimodal robustness).
- **Language is often not being used.** VLA-Arena ablated the instruction away and found LIBERO
  performance dropped only **28%**, implying policies lean on vision and layout priors rather than
  the command. Benchmarks designed to be text-indispensable (e.g. InstructMove) exist precisely
  because most are not.
- **Failures are not attributed.** Aggregate success rates don't say whether the language, the
  perception, or the controller broke. Lang2Act's three-layer attribution is already an answer to this.

So the thing the field is short of is not another manipulation system. It is **instrumentation**:
test sets that discriminate, perturbations that are principled, and failures that are localised to a
layer. That is what this repo is, structurally, already built to be.

### Reference points to position against

- **SayCan** (*Do As I Can, Not As I Say*) — LLM proposes, a learned affordance function scores
  feasibility. Its own ablations report 67% / 74% planning success for reduced variants against 84%
  for the full system, which is a good template for how to structure a baseline comparison.
- **Code as Policies** — LLM writes executable policy code rather than selecting from a skill set;
  ships prompts and ablations on generalisation and scaling. Note a 2024 multi-agent paper reports it
  *completely failed* in a zero-shot setting, so it should be reimplemented carefully and reported
  honestly rather than used as a strawman.
- **CALVIN** — long-horizon language-conditioned control, scored by average number of sub-tasks
  completed in a chain. The right model for Lang2Act's long-horizon extension.

---

## Part 3 — The repositioning

**Stop pitching the system. Start pitching the instrument.**

> **Current framing:** "A simulated Franka Panda that takes a typed command, carries it out, and tells
> you whether it worked."
>
> **Research framing:** "Language-conditioned manipulation is scored with aggregate success rates
> that don't say *which stage failed*. Lang2Act is a simulated tabletop benchmark whose every stage —
> speech, perception, planning, control — is independently instrumented and independently ablatable,
> so a failure can be attributed to a layer and an error at one stage can be traced as it propagates
> to the next. We use it to measure how speech-recognition error and perception error propagate into
> task failure, and how much of the planner's apparent spatial competence is actually supplied by
> the scene description rather than by the model."

Three reasons this framing works:

1. **It makes the missing features into experiments rather than features.** A camera is not "adding
   vision"; it is *activating a failure category that was empty by construction*. A microphone is not
   "adding voice"; it is *attaching a measurable noise source upstream of language*.
2. **It is honest about simulation.** An instrumentation and evaluation contribution does not need
   hardware to be valid. A policy-learning contribution does. Choose the one you can actually defend.
3. **It plays to what is already built.** The frozen test set, the closed failure vocabulary, the
   layer attribution and the per-episode logs are already the hard parts of a benchmark paper.

### The target claims

Three findings, each a single measurable sentence:

- **C1 (error propagation):** *"A word error rate of w in the spoken command produces a task-success
  drop of f(w), and the loss is concentrated in object-name substitutions, not in syntax."*
- **C2 (perception cost):** *"Replacing oracle state with an open-vocabulary detector costs Δ points
  of end-to-end success, of which k% is attributable to the perception layer, and the dominant mode
  is X."*
- **C3 (where the competence lives):** *"Removing the precomputed spatial-facts block costs relational
  commands Δ points, i.e. the planner's spatial reasoning is substantially supplied by the describer,
  not by the model."*

C3 is the cheapest and arguably the most interesting, because it directly echoes the field's finding
that benchmarks don't actually test what they claim to test. It needs no new subsystem — just a flag.

---

## Part 4 — The plan

Phases continue the repo's existing numbering and keep its gate discipline: **each phase has a
measurable gate, and nothing proceeds until the gate passes.**

---

### Phase 7 — Get a real number (foundation; do this first)

Nothing else is worth doing while the only reported result is from the regex stand-in.

**Work**

1. Run `lang2act eval --seeds 3 --llm anthropic` and paste the real `summary.md` into the README.
2. Add `--trials N` to the eval so each (command, seed) runs N times; LLM sampling is stochastic and
   one trial per cell is not a measurement.
3. Report **Wilson score intervals** on every success rate, and per-category.
4. Add a `--models` sweep writing a comparison table: success, plan validity, mean latency,
   cost per command, tokens.
5. Run three models minimum — a frontier model, a mid-tier model, and a small **local** Ollama model.
   The local one matters: it shows the result isn't just "I called an API," and it gives a cost-free
   lower bound anyone can reproduce.

**Gate:** README's Results section contains a real multi-model table with intervals, and the `mock`
row is relabelled as a robot-stack control rather than a result.

**Why it comes first:** it is a day or two of work, it is the single largest credibility gap, and every
later phase needs a baseline to compare against.

---

### Phase 8 — Ablations: where does the competence actually live?

Cheap, requires no new subsystem, and produces claim **C3**.

**Work**

Add eval flags that degrade the information available to the planner, one axis at a time:

| Flag | Removes | Tests |
| --- | --- | --- |
| `--no-spatial-facts` | the `pairwise_relations` block | whether relational success is the model's or the describer's |
| `--no-coordinates` | numeric x/y/z, keeping qualitative state | whether the model reasons geometrically or lexically |
| `--no-scene` | the whole observation; command only | the language-indispensability check, mirroring VLA-Arena |
| `--shuffled-names` | renames `red_cube` → `object_1`, colour stated in prose | whether success is name-matching rather than grounding |
| `--no-replan` | *(already exists)* | recovery's contribution |
| `--no-validator` | schema/enum rejection | how often the validator is what's saving the run |

`--no-scene` and `--shuffled-names` are the two that bite. If the system still scores well with no
scene description at all, the benchmark is measuring layout priors — and *finding that out and
reporting it* is a result, not a failure.

**Gate:** a one-page ablation table with intervals, and a written interpretation of which layer each
category's performance actually comes from.

---

### Phase 9 — Perception: make the empty failure column real

This is the phase the architecture was already designed for — `describe.py`'s own docstring says
swapping in real vision is "a change to this module only."

**Work**

1. **Render.** `scene.py` already adds cameras (`_add_cameras`). Add wrist and over-shoulder views;
   render RGB **and** depth via MuJoCo's offscreen renderer.
2. **Detect.** Open-vocabulary detection so object names come from the command's own vocabulary
   rather than a fixed class list. Current practice is a grounded detector feeding a promptable
   segmenter — Grounding DINO or OWLv2 producing boxes, SAM 2 (or SAM 3) taking the highest-scoring
   box as a prompt to produce a mask. Bonn's RA-L work prompts SAM 2 from detections to track
   without re-running the detector every frame, and adds a **validation step to suppress
   hallucinated tracks** — do the same; a hallucinated object in a control loop is worse than a
   missed one. Run a small detector comparison on your own renders rather than trusting vendor mAP
   numbers, which disagree sharply between sources.
3. **Lift to 3D.** Mask centroid + depth + known camera intrinsics → object pose. Report pose error
   against ground truth; this is a clean, defensible accuracy number.
4. **Swap in behind the existing seam.** A `PerceptionBackend` interface with `oracle` (current
   behaviour) and `vision` implementations, selected by `--perception`. `describe.py` consumes either.
5. **The experiment.** Run the full frozen set under both. The `perception` failure column now
   populates for the first time. Break it down: missed detection, misclassification, pose error
   beyond grasp tolerance, hallucinated object.
6. **Perturbations**, following LIBERO-Plus's seven factors but scoped to what matters here:
   distractor objects not named in any command, lighting and table texture changes, camera pose jitter,
   and sensor noise on depth. Report success as a curve against perturbation magnitude, not a point.

**Gate:** pose error reported against ground truth; the full set run under oracle and vision with the
success gap attributed by layer; a robustness curve over at least three perturbation axes.

**Note on scope:** detection runs offline per-observation, not at control rate. This keeps it tractable
on CPU and is honest — say "perception is queried once per planning step," don't imply closed-loop
visual servoing.

---

### Phase 10 — Voice: a measurable noise source upstream of language

Framed as an error-propagation study, this is a genuine contribution. Framed as "you can talk to it,"
it is a gimmick. Frame it the first way.

**Work**

1. **Pipeline.** Voice activity detection (Silero) → ASR (`faster-whisper`) → existing planner. Wake
   word optional; if included, use a dedicated lightweight engine (OpenWakeWord) rather than running
   ASR continuously, which is the standard recommendation and the usual latency mistake. Reference
   implementations to study: RealtimeSTT, EdgeVox.
2. **Report latency honestly, measured on your own machine,** broken into VAD → ASR → plan → execute.
   Community reports vary wildly (seconds on CPU, ~12× real-time for Whisper-tiny on Jetson Orin),
   so published figures are not transferable. Measure, don't cite.
3. **Model-size sweep:** tiny / base / small, trading word error rate against latency.
4. **The experiment — this is the part that matters.** Build a spoken version of the frozen 30-command
   set (synthesised TTS across several voices, plus your own recordings), then evaluate **downstream
   task success as a function of upstream word error rate**, injecting controlled noise: additive
   background noise at several SNRs, and accented or non-native speech. Report the chain:
   **WER → plan validity → task success.** Then break down *which* transcription errors are costly.
   The hypothesis worth testing: object-name substitutions ("red" → "read", "bowl" → "ball") are
   catastrophic because they hit the validator's object enum, while syntactic noise is absorbed. If
   true, that is a concrete, actionable finding about where to spend robustness effort.
5. **Mitigation, evaluated:** constrain ASR decoding to the scene's actual vocabulary (the object enum
   is already built per-scene in `planner.py`), and measure how much of the loss that recovers. This
   closes the loop between the perception stack and the language stack, and it is the kind of small
   systems insight that reads as real.

**Gate:** a WER-vs-success curve across at least three noise conditions, an error-type breakdown, and
a measured improvement from vocabulary-constrained decoding.

---

### Phase 11 — A test set that discriminates

The current set has a ceiling problem: the robot stack already scores 100% on it. Published benchmarks
are being rebuilt for exactly this reason.

**Work**

1. **Grow it** to ~150 commands so category-level intervals are tight enough to compare models.
2. **Add categories that are currently absent:**
   - **Long-horizon** — chained sub-tasks, scored CALVIN-style by *average sub-tasks completed*
     rather than all-or-nothing. This is the single biggest discriminator you can add.
   - **Negation and exclusion** — "put everything except the red cube in the bowl."
   - **Counting and quantifiers** — "put two cubes in the bowl."
   - **Ordering constraints** — "put the red cube in the bowl before the green one."
   - **Underspecified-but-inferable** — distinct from *ambiguous*: only one cube is reachable, so a
     competent planner should act, not ask. This separates appropriate caution from over-refusal,
     and over-refusal is a real failure mode that current categories can't see.
   - **Corrections mid-episode** — "no, the other one."
3. **Keep v1 frozen and intact** as a reported comparison point. Version the set (`v1`, `v2`) and
   report both. Never edit a frozen file; add alongside.
4. **Richer scenes:** more objects, stackable targets, distractors, occlusion — required for
   perception to be non-trivial.

**Gate:** v2 published, both versions runnable, and v2 demonstrably discriminating — i.e. the models
that tie at ceiling on v1 separate on v2.

---

### Phase 12 — Baselines

Comparison is what separates a study from a demo, and the `LLMBackend` interface makes this far cheaper
than it would normally be.

**Work** — implement as alternative planners behind the existing interface:

1. **SayCan-style:** LLM scores candidate next skills, multiplied by an affordance score (here,
   computable exactly from sim state — reachability, graspability). Greedy step-by-step rather than
   whole-plan.
2. **Code-as-Policies-style:** the model emits Python against the skill API instead of JSON. Sandbox
   it. Report honestly — this approach has been reported to fail badly zero-shot, and confirming or
   contradicting that on your set is itself a result.
3. **Ablated Lang2Act:** no validator, no re-plan, no verification — i.e. "LLM → open loop," which is
   what most naive implementations actually are.
4. **A non-LLM upper bound:** the existing `mock` planner, correctly relabelled. It is the ceiling the
   robot stack can reach when language understanding is free.

**Gate:** a four-row comparison on the same frozen set, same seeds, same trials, with intervals,
plus cost and latency.

---

### Phase 13 — Reproducibility

This is the part that converts "nice repo" into "a reviewer could run this."

**Work**

1. **CI** — GitHub Actions running `pytest` headless on every push, plus a nightly short eval with the
   local model.
2. **Pinned environment** — lockfile, and a container with MuJoCo + OSMesa + the vision models so
   `docker run` reproduces the headline number.
3. **One command** — `make reproduce` regenerating every table in the README from scratch.
4. **Release the artifacts** — all episode JSON logs, not just summaries, so the failure attribution
   is auditable. Archive with a DOI (Zenodo) and cite it in the README.
5. **Model card / eval card** — what the benchmark measures, what it does not, known failure modes,
   where the numbers came from.
6. **Housekeeping** — remove committed `.pytest_cache/`, add pre-commit, type-check with `mypy`,
   adopt conventional commits. Seven commits for 4,700 lines reads as a code dump; from here on,
   commit granularly, because the history *is* the engineering journey reviewers say they want to see.

**Gate:** a clean clone on a different machine reproduces every README number with one command.

---

### Phase 14 — Dissemination

Unpublished work doesn't travel. This is the phase people skip and it is worth more than another
feature.

**Work**

1. **The write-up.** 8–10 pages, paper-shaped: motivation (the evaluation bottleneck), system,
   benchmark design, experiments (Phases 7–12), findings C1–C3, limitations, related work. Even if it
   is never submitted anywhere, *writing it* is what forces the work to be research rather than code.
2. **Submit it to a workshop.** This is realistic, not aspirational — the venues exist and routinely
   accept exactly this scale of work: ICRA's workshops on VLMs for navigation and manipulation, the
   CoRL workshop on language and robot learning, the NeurIPS robot-learning workshop. Several
   well-known papers began as spotlights there. Target the next open call.
3. **arXiv preprint** regardless of workshop outcome, so there is a citable link on the CV.
4. **Project page** — GitHub Pages: the claim, the demo reel, the tables, links to code and logs.
5. **Demo reel** — finish the outstanding Phase 6 item. 90 seconds: a simple pick, a relational place,
   a multi-object tidy, a clarifying question, a refusal, a **spoken** command, and a **vision-driven**
   run with the detector overlay visible. The overlay is what makes the perception work legible in
   three seconds.
6. **Tailor per application.** One paragraph mapping the work onto each target lab's agenda — the
   advice to tailor to a specific lab is near-universal and almost universally ignored.

**Gate:** preprint on arXiv, project page live, reel embedded, one workshop submission made.

---

## Part 5 — Schedule and sequencing

Ordered by **credibility gained per unit of effort**, which is deliberately *not* the order of
technical interest.

| Phase | Effort | Impact | Depends on |
| --- | --- | --- | --- |
| **7 — Real number** | ~2 days | **Critical** | — |
| **8 — Ablations** | ~4 days | **High** | 7 |
| **13 — Reproducibility** | ~4 days | High | 7 |
| **9 — Perception** | ~3 weeks | **High** | 7 |
| **11 — Test set v2** | ~1 week | High | 8 |
| **10 — Voice** | ~2 weeks | Medium-high | 7 |
| **12 — Baselines** | ~1.5 weeks | **High** | 7, 11 |
| **14 — Dissemination** | ~2 weeks | **Critical** | all |

Roughly 11–12 weeks of focused part-time work.

**Three suggested stopping points**, so the project is presentable at every stage rather than only at
the end:

- **Milestone A (≈1.5 weeks): defensible.** Phases 7 + 8 + 13. Real multi-model numbers with
  intervals, an ablation table, reproducible. Already stronger than most portfolio projects, and
  enough to put on a CV honestly.
- **Milestone B (≈6 weeks): a study.** Add 9 and 11. Perception is real, the failure column is
  populated, the test set discriminates. This is a workshop paper.
- **Milestone C (≈12 weeks): a contribution.** Add 10, 12, 14. Full-stack instrumentation, published
  baselines, preprint. This is something a supervisor reads as the start of a research direction.

**Do Phase 7 this week.** It is two days and it is the difference between reporting a result and
reporting nothing.

---

## Part 6 — Risks and honest limits

| Risk | Mitigation |
| --- | --- |
| **"It's only simulation."** | Don't fight it — pick a contribution that doesn't need hardware. Instrumentation and evaluation is valid in sim; policy learning is not. Say so explicitly, and note that the Panda model is the same one most published work uses. Never imply a sim-to-real claim you haven't tested. |
| **Vision on CPU is slow.** | Query perception once per planning step, not at control rate, and say that plainly. Consider distilling to a small detector if frame rate becomes a problem. |
| **API cost across many trials.** | Cache (already implemented). Run broad sweeps on the local Ollama model and reserve frontier models for headline rows. Report cost per command as a result in its own right. |
| **Ablations might show the system is less impressive than it looks.** | That is the finding, and it is a better one than a flattering number. The field is actively publishing exactly this kind of negative result. Report it. |
| **Scope creep across four subsystems.** | The gate discipline already in the repo is the defence. No phase starts until the previous gate passes. If time runs short, stop at Milestone A or B — both are coherent, presentable artifacts. |
| **Benchmark credibility needs independent use.** | Make v2 trivially installable, document how to add a task, and invite it. Even two outside users is a differentiator. |

### What to keep claiming carefully

- The `mock` 100% is a robot-stack control, never a result. The README says this; keep saying it.
- `perception = 0` in v1 is a structural property, not an achievement.
- Latency and WER figures must be measured on your own machine; published numbers for both vary by
  an order of magnitude across hardware.
- Detector comparisons from vendors disagree sharply with each other. Benchmark on your own renders.

---

## Sources consulted

- [The Evaluation Bottleneck of Vision-Language-Action Models: An Evaluation-Centric Survey](https://www.preprints.org/manuscript/202606.0425)
- [VLA-Arena: An Open-Source Framework for Benchmarking Vision-Language-Action Models](https://arxiv.org/pdf/2512.22539)
- [LIBERO-PRO: Towards Robust and Fair Evaluation of VLA Models Beyond Memorization](https://arxiv.org/pdf/2510.03827)
- [LIBERO-VIFO: Benchmarking the Capability and Safety of Visual Cue Following in VLA Models](https://arxiv.org/pdf/2608.17600)
- [LIBERO-MOR: A Multimodal Robustness Benchmark Across the VLA Pipeline](https://arxiv.org/pdf/2611.28867)
- [InstructMove: A Text-Indispensable Benchmark for Instruction-Following](https://arxiv.org/pdf/2608.22990)
- [Do As I Can, Not As I Say: Grounding Language in Robotic Affordances (SayCan)](https://arxiv.org/pdf/2204.01691)
- [Code as Policies: Language Model Programs for Embodied Control](https://arxiv.org/pdf/2209.07753)
- [MALMM: Multi-Agent Large Language Models for Zero-Shot Robotics Manipulation](https://arxiv.org/pdf/2411.17636)
- [Leveraging Vision-Language Models for Open-Vocabulary Instance Segmentation and Tracking (RA-L 2025)](https://www.ais.uni-bonn.de/papers/RA-L_2025_Paetzold_Nogga.pdf)
- [Best Zero-Shot and Open-Vocabulary Detection Models (Roboflow)](https://roboflow.com/blog/best-zero-shot-open-vocabulary-detection-models)
- [Zero-shot object detection models (Ultralytics)](https://www.ultralytics.com/blog/zero-shot-object-detection-models)
- [RealtimeSTT](https://github.com/KoljaB/RealtimeSTT/blob/master/README.md) · [EdgeVox](https://pypi.org/project/edgevox/0.1.2/) · [speech-to-speech](https://github.com/troed/speech-to-speech)
- [How to Build an AI & Robotics Portfolio That Stands Out](https://bettermindlabs.org/post/how-to-build-an-ai-and-robotics-portfolio-that-demonstrates-real-ownership)
- [SOP for Robotics: How to Write a Winning Statement of Purpose](https://blog.sopwriteronline.com/sop-for-robotics/)
- [RoboLab — Join the Lab](https://robolab.ca/join)
