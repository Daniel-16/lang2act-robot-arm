# Lang2Act: attributing failure in language-conditioned manipulation

**A tabletop benchmark in which speech, perception, planning and control are independently instrumented, so a failure can be localised to a layer and an error at one stage can be traced into the next.**

Daniel Oloruntoba · [github.com/Daniel-16/lang2act-robot-arm](https://github.com/Daniel-16/lang2act-robot-arm)

---

## Abstract

Language-conditioned manipulation is overwhelmingly reported as a single aggregate success rate. That number cannot say whether a failure came from misheard speech, a missed detection, a wrong plan, or a slipped grasp, and recent evidence suggests it frequently does not even measure language understanding: benchmark scores survive the removal of the instruction. We present Lang2Act, a simulated Franka Panda tabletop benchmark built the other way round, around attribution rather than aggregation. Four stages are separately instrumented and separately ablatable: an ASR channel with a controlled, phonetically-grounded error model; a perception backend that can be switched between simulator ground truth and a camera, where the *believed* pose is what the arm reaches for; a planner with six information-channel ablations; and a verified executor whose eleven closed failure reasons map onto three layers. We contribute (i) two frozen command sets, the second adding long-horizon, negation, counting, ordering and *underspecified* categories after the first saturated, (ii) three studies (speech-error propagation, the cost of replacing oracle state with a camera, and where the planner's spatial competence actually resides), and (iii) the finding, as a methodological result, that the system's own perception degrades *non-monotonically*: it hallucinates confidently before it fails silently. All rates are reported with Wilson intervals; all numbers are regenerated from logged runs by one command.

---

## 1. Motivation

A robot that fails to put the red cube in the bowl has failed in one of at least four distinct ways. It may have misheard the command; it may not have seen the cube; it may have planned to put it *in front of* the bowl rather than *in* it; or it may have planned correctly and dropped it. These four call for completely different remedies, and a success rate of 0.78 distinguishes none of them.

This is not a hypothetical concern. Surveys of vision-language-action evaluation describe an "evaluation bottleneck": leading models now cluster above 98% on LIBERO, which has largely exhausted its ability to separate systems, and a family of successor benchmarks exists specifically to recover discriminative power along axes the original did not perturb. More pointedly, when VLA-Arena removed the language instruction altogether, LIBERO performance fell by only about 28%, because the policies were leaning on visual and layout priors rather than on the command. A benchmark that scores well without the instruction is not measuring instruction-following.

Lang2Act takes the opposite design stance. Rather than adding capability and reporting one number, it adds **instrumentation** and reports where the number comes from. Every layer boundary in the system is a place the harness can cut, and every cut is an experiment.

### 1.1 Claims

- **C1 (speech).** Transcription errors are not fungible. At matched word error rate, errors landing on object references cost far more than errors landing on function words, because the plan schema validates object names against a per-scene enum. The mitigation, constraining the transcript to that same enum, is nearly free and recovers most of the loss.
- **C2 (perception).** Replacing oracle state with a camera is measurable end-to-end, and the dominant failure mode is identifiable. The perception failure column, structurally empty in v1, becomes real.
- **C3 (planning).** A measurable fraction of the planner's apparent spatial competence is supplied by the scene description rather than by the model, and ablating the description quantifies which.

---

## 2. System

### 2.1 Layering

```
speech → ASR → perception → describer → planner → validator → executor → skills → MuJoCo
```

Everything above a line may be wrong without breaking anything below it. The design rule throughout is: **the LLM decides what, deterministic code decides how, the simulator decides whether it worked, and the harness decides who is to blame.**

### 2.2 The skill contract

Five skills (`move_to`, `grasp`, `lift`, `place`, `release`), each returning `{ok, reason}` and each proving its own postcondition from simulator state rather than assuming success. `grasp` requires both finger pads in contact, which rejects the common failure of closing the jaws on air. `lift` requires the object to be both clear of the table and still held. Failure reasons are a closed vocabulary of eleven values, so failures group rather than accumulating as free text.

### 2.3 Perception, and why the believed pose must drive the arm

The perception backend is selectable between `oracle` (ground truth from MuJoCo, the v1 behaviour and the control condition) and `vision` (render RGB-D, segment, back-project).

The design decision that makes this a perception experiment rather than a cosmetic one: **`Skills._pos`, the single chokepoint through which every commanded target position flows, is routed through perception.** A pose error therefore makes the fingers close on an edge and the grasp postcondition fail for real. Postconditions and goal checks read `Skills._truth_pos` instead, because the simulator, not the camera, decides whether the task succeeded. Without this split, perception error could only ever corrupt the prompt, and no perception error could cause a control failure.

The default detector is a calibrated colour-threshold segmenter operating inside a depth-gated workspace volume. The gate matters more than it sounds: MuJoCo's skybox is blue and its floor plane grey-blue, and without a depth gate both segment as "a blue cube". Back-projecting every pixel once and discarding those outside the known table volume is cheaper than reasoning about background per blob, and it is the thing a depth camera buys over a bare colour threshold. An open-vocabulary path (OWLv2-class, prompted with the command's own nouns) sits behind the same interface for hardware that can afford the weights.

Perception is *described* once per planning step and *re-rendered* whenever the simulator has advanced. This is deliberately not closed-loop visual servoing, and the distinction is stated rather than blurred, but a single frozen frame per episode is also wrong, as section 5.1 records.

### 2.4 The controlled speech channel

Real audio cannot be asked to sit at exactly 10%, 20% and 30% WER, and a curve needs points one chooses. Speech therefore enters through a synthetic channel driven by a phonetic confusion table (`red`→`read`, `bowl`→`ball`, `cube`→`cub`) partitioned into two disjoint halves:

- **content**: object nouns, colours, spatial relations, which are the words the plan schema validates against;
- **function**: articles, prepositions, verbs, which raise WER without touching any reference the planner needs.

Comparing these *at matched WER* is the experiment. A `faster-whisper` backend runs the identical downstream pipeline on real audio to validate one point on the curve; it is not the measuring instrument, and published latency figures for it vary by an order of magnitude across hardware, so they are measured rather than cited.

---

## 3. Benchmark design

### 3.1 Two frozen sets

**v1** (30 commands) covers simple placement, paraphrase, relational placement, multi-object, ambiguous (must ask, must not move) and infeasible (must refuse, must not move).

**v2** (146 commands) exists because v1 saturated: the robot stack scores 100% on it (90/90, Wilson 95% CI [95.9, 100.0]), so it can no longer separate planners. v2 adds five categories chosen to discriminate:

| Category | n | What it catches |
| --- | ---: | --- |
| `long_horizon` | 16 | Chained sub-tasks, scored CALVIN-style by sub-tasks completed *in sequence*. All-or-nothing on a four-step chain mostly measures step one. |
| `negation` | 14 | "everything except the red one". Over-inclusion is a failure, not a near miss. |
| `counting` | 14 | "two cubes". Both "all" and "one" are wrong. |
| `ordering` | 10 | "red before green", checked against release order in the episode log. |
| `underspecified` | 12 | Only one referent exists, so asking is over-caution. |

`underspecified` is the contribution worth arguing for. It is the **mirror of `ambiguous`**: the two together separate appropriate caution from refusal to act. A system can score perfectly on `ambiguous` by asking a question whenever it is uncertain, including when it should not be. No category in v1 can see that, and over-refusal is a real deployment failure.

### 3.2 Goals are independent of the executor

Goal checks read only the recorded final state. Superlatives ("the cube nearest the bowl") resolve against the **starting** layout, so a goal is fixed before the episode runs and cannot drift as the robot moves things; a guard rejects degenerate cases (a goal resolving to its own reference) before any run starts, and every seed in v2 was selected to pass it on all three seeds it runs on.

### 3.3 Uncertainty

Every success rate is a binomial proportion over a finite sample and is reported with a **Wilson score interval**. The reason is specific: the project's v1 headline is a perfect score, and the normal approximation reports 30/30 as `[1.0, 1.0]`: certainty from thirty samples. Wilson reports `[88.6, 100.0]`, which is the honest statement. Comparisons carry a two-proportion test, because at this sample size "is this gap real or is it ninety episodes of noise?" must be asked before anything is written down.

### 3.4 Attribution

Three layers. **perception**: the camera lost, moved or invented an object. **planner**: a schema-invalid plan, a plan naming the wrong object, a wrong status, *or every step verifying while the goal went unmet*. **controller**: a good plan the arm failed to execute.

The fourth case under *planner* is the one aggregate metrics cannot express, and it occurs in practice. Section 5.3 gives an instance.

---

## 4. Baselines

Implemented behind the same seams, so everything below the planner is bit-identical and the conditions differ only in how a plan is produced.

- **`saycan`**: candidate skills enumerated from the scene, scored by the model, multiplied by an affordance. In the original the affordance is a learned value function; in simulation it is computable exactly (reachable, graspable, gripper free), which makes this baseline *stronger* than the paper's, not weaker. Its cost is one model call per step, which on CPU-only local inference is prohibitive over a full set; it is run on a named subset and the subset is reported with the number.
- **`cap`**: Code-as-Policies-style, the model writes Python against the skill API. Execution happens in a namespace holding the skill recorder, the object lists, and no builtins, so a broken or hostile program produces a bad *plan* rather than a bad *action*; the validator then rejects it. A prior multi-agent study reports this approach failing completely zero-shot, and confirming or contradicting that here is itself a result.
- **`openloop`**: Lang2Act with no schema repair, no step verification and no re-plan. This is what most naive LLM-to-robot pipelines actually are, and it isolates how much success is owed to the parts that check things rather than to the model.
- **`mock`**: a regex stand-in, the non-LLM ceiling. It measures what the robot stack achieves when language understanding is free. It is a control, never a result, and it is explicitly unsuitable for the ablation study (it ignores the observation entirely) and a poor proxy in the voice study (it is unusually brittle to word substitution).

---

## 5. Results

Hardware throughout: four CPU cores, no GPU, 14 GB RAM. The local planner is `deepseek-r1:latest` (7.6B, Q4_K_M) via Ollama.

### 5.1 The robot stack

IK is end-to-end accurate to **0.42–0.66 mm** mean and 1.27 mm worst case over 100 targets, counting the IK solution and the servo tracking it together. Gravity compensation accounts for most of it; without it the arm sags 6–8 mm.

On v1 with the `mock` control, the stack scores **90/90 = 100.0% [95.9, 100.0]** across 30 commands × 3 seeds, with zero grasp failures. On v2 the same control scores **45/146 = 30.8% [23.9, 38.7]**. That gap is the justification for v2 in a single line.

### 5.2 Perception

Over 6 scenes and 18 object estimates, pose error against ground truth is **5.44 ± 0.30 mm** mean, 6.80 mm max, with zero missed and zero hallucinated detections on the clean condition. This is comfortably inside grasp tolerance, which is the only threshold that matters: beyond roughly a centimetre, a perception error stops presenting as a perception failure and starts presenting as a controller failure.

**The robustness curve is the more interesting result.** Sweeping illumination:

| `lighting` | Detected | Max pose error | Hallucinated |
| ---: | ---: | ---: | ---: |
| 1.00 | 3/3 | 5.4 mm | 0 |
| 0.40 | 3/3 | 5.1 mm | 0 |
| 0.25 | 3/3 | 5.7 mm | 0 |
| **0.15** | 3/3 | **209.3 mm** | **5** |
| 0.05 | 0/3 | n/a | 0 |

Detection does not degrade gracefully. At 0.15 it reports the right *number* of objects with confident, wildly wrong poses and five spurious extra detections; only at 0.05 does it fail silently. A monitor watching detection counts would see nothing wrong at exactly the point the system became dangerous. This is a general argument for validating detections against expected object geometry, which the pipeline does, rather than trusting a detector's own confidence.

### 5.3 What a real planner gets wrong

Runs with the local model are still accumulating at the time of writing (2–4 minutes per episode on this hardware; `make studies` resumes from a response cache). The first failure mode to appear is precisely the one the attribution scheme exists to express:

```
command:  put the green cube in the bowl
plan:     move_to(green_cube) · grasp(green_cube) · lift(0.15)
          · place(relation="in_front_of", reference="bowl") · release()
steps:    5 / 5 verified
goal:     green_cube in_bowl = False        →  layer: planner
```

Every skill did exactly what it promised and proved it. The plan asked for the cube to be placed *in front of* the bowl rather than *in* it: the model selected the relational form of `place` when the target form was required. An aggregate score records a failure and stops. The layer breakdown states that control was sound and the plan was wrong, which is the actionable version of the same episode.

### 5.4 Speech

The mechanism is validated end-to-end; the headline curve needs the real planner, because the regex control is unrepresentatively brittle to word substitution. Illustrative single case at WER 0.43 on the content channel:

```
reference:  "put the red cube in the bowl"
heard:      "put the bread cub in the boll"   → clarify, task failed
corrected:  "put the red cube in the bowl"    → success
```

Vocabulary-constrained decoding recovers the reference exactly. It is deliberately conservative: it refuses ambiguous matches and applies a tighter edit budget to short tokens, because inventing the wrong referent is worse than failing to resolve one. An earlier version without those guards rewrote "put **de** red cube" as "put **red** red cube", the mitigation causing the harm it was added to prevent.

---

## 6. What went wrong while building this

Three defects are recorded because each would have produced a confident, wrong published number, and each was caught by a check rather than by inspection.

**A frozen perception snapshot.** Routing poses through perception initially installed a static snapshot taken at planning time. Multi-object placement collapsed from 100% to 0%, because after the first cube was placed, the second placement computed its free slot from stale positions. The fix distinguishes the two backends properly: the oracle exposes *no* pose source, so skills read live state; vision re-renders when the simulator has advanced. A snapshot is wrong even for an oracle.

**A lighting axis that did nothing.** The scene is lit by MuJoCo's default headlight in addition to three light objects, and only the light objects were being dimmed. Every "dark" condition was in fact fully lit, and the robustness sweep would have reported that illumination does not affect detection, a plausible-looking and completely false result. Caught by a test asserting that darkness must cost something.

**An interval that violated its own invariant.** `wilson()` returned an upper bound a few ulps below the point estimate at k = n, breaking `low ≤ point ≤ high`, which every table formatter assumes.

The general lesson is unflattering and worth stating: each of these made the system look *better* or *more robust* than it was, and none would have been visible in a summary table.

---

## 7. Limitations

The honest boundary of what is claimed.

- **Simulation only.** No hardware, no ROS, no sim-to-real. The contribution is instrumentation and evaluation, which does not require hardware to be valid. No policy-learning or transfer claim is made, which would.
- **The default detector is calibrated to known object colours.** It is chosen for being free to run and measurably fragile, not for being open-vocabulary recognition.
- **Perception is not closed-loop.** Poses refresh between skills, not during trajectories.
- **The spoken set is synthetic by default.** The controlled channel is the instrument; real-audio results are one validation point and are hardware-dependent.
- **The planner is a 7B local model.** It is what four CPU cores can afford. Latency and cost are reported per condition so the trade-off is visible, but the conclusions are about *the method of measurement*, and a frontier model would move every level while leaving the instrument intact.
- **Small sample sizes.** Even at 146 commands, per-category cells hold 10–18 episodes, and the intervals say so plainly.
- **No learned components, rigid objects only, no planned collision avoidance, fixed 12 cm relational offsets, and a small workspace.**

---

## 8. Conclusion

Lang2Act is not a better manipulation system; it is an instrument for finding out which part of one is failing. The engineering that makes it an instrument (a single chokepoint for believed poses, ablations as pure observation transforms, a closed failure vocabulary, goals independent of the executor, and an interval on every rate) is cheap relative to the clarity it buys. The project's own defects make the argument better than its successes do: on three occasions a plausible number was wrong in a direction that flattered the system, and in each case a layer-specific check caught what an aggregate score would have hidden.

### Future work

The immediate items, in order: complete the local-model sweeps and report the three claims with intervals; run a second, stronger model to separate instrument from subject; exercise the open-vocabulary detector where hardware allows, and compare its failure modes against the colour baseline; add mid-episode corrections ("no, the other one"), which v2 deliberately omits because the harness cannot yet deliver a second utterance into a running episode; and seek outside use of the command sets, since a benchmark no one else has run is a proposal rather than a benchmark.

---

## References

1. *The Evaluation Bottleneck of Vision-Language-Action Models: An Evaluation-Centric Survey.* https://www.preprints.org/manuscript/202606.0425
2. *VLA-Arena: An Open-Source Framework for Benchmarking Vision-Language-Action Models.* https://arxiv.org/pdf/2512.22539
3. *LIBERO-PRO: Towards Robust and Fair Evaluation of VLA Models Beyond Memorization.* https://arxiv.org/pdf/2510.03827
4. *LIBERO-VIFO: Benchmarking the Capability and Safety of Visual Cue Following in VLA Models.* https://arxiv.org/pdf/2608.17600
5. *LIBERO-MOR: A Multimodal Robustness Benchmark Across the VLA Pipeline.* https://arxiv.org/pdf/2611.28867
6. *InstructMove: A Text-Indispensable Benchmark for Instruction-Following.* https://arxiv.org/pdf/2608.22990
7. Ahn et al. *Do As I Can, Not As I Say: Grounding Language in Robotic Affordances.* https://arxiv.org/pdf/2204.01691
8. Liang et al. *Code as Policies: Language Model Programs for Embodied Control.* https://arxiv.org/pdf/2209.07753
9. *MALMM: Multi-Agent Large Language Models for Zero-Shot Robotics Manipulation.* https://arxiv.org/pdf/2411.17636
10. Paetzold & Nogga et al. *Leveraging Vision-Language Models for Open-Vocabulary Instance Segmentation and Tracking.* RA-L 2025. https://www.ais.uni-bonn.de/papers/RA-L_2025_Paetzold_Nogga.pdf
11. Mees et al. *CALVIN: A Benchmark for Language-Conditioned Policy Learning for Long-Horizon Robot Manipulation Tasks.*
12. Todorov et al. *MuJoCo*, and DeepMind *MuJoCo Menagerie* (Franka Emika Panda model).
