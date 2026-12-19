# paper/

The Lang2Act preprint, in LaTeX, and the PDF built from it.

```
lang2act-preprint.tex    master file; inputs everything below
preamble.tex             class, fonts (Times via newtx), colours, macros
sec0-front.tex           title block and abstract
sec1-intro.tex .. sec9-conclusion.tex
fig-saturation.tex       Figure 3 and Table 4 (full-width float)
fig-forest.tex           Figure 6
refs.tex                 bibliography (hand-written thebibliography)
figures/                 the screenshots
```

## Build

```bash
cd paper && pdflatex lang2act-preprint.tex && pdflatex lang2act-preprint.tex
```

Two passes are needed for cross-references. There is no BibTeX step: the
bibliography is a literal `thebibliography` environment in `refs.tex`.

Requires `texlive` with `newtx`, `pgfplots`, `tcolorbox`, `booktabs`,
`microtype`, `stfloats` and `balance`. No `latexmk` needed.

## Where the numbers come from

Every figure in the results sections is drawn from a run under `results/`:

| Paper | Source run | Regenerate with |
| --- | --- | --- |
| Tab. 3 (IK) | `lang2act ik-test --points 100 --seed 2` | `make reproduce` |
| Tab. 3 (pose) | `lang2act.report pose --seeds 8` | `make reproduce` |
| Fig. 3, Tab. 4 | `results/v1-mock-oracle`, `results/v2-mock-s1` | `make reproduce` |
| Fig. 4, Tab. 5 | `results/voice-mock` | `lang2act.eval --voice-study --category simple --seeds 2` |
| Tab. 6 (top) | `results/perception-mock` | `lang2act.eval --compare-perception --seeds 3` |
| Fig. 5, Tab. 6 | `results/sweep-lighting-e2e` | `lang2act.eval --category simple --seeds 3 --perception vision --sweep lighting` |
| Fig. 6, Tab. 7, 8 | `results/ablation-deepseek/*` | `make studies` |
