# Neural Networks Reproducibility Snapshot — Regime-Dependent OPE & CG-BAN-COPE

Public, named reproducibility snapshot for the *Neural Networks* (Elsevier) manuscript:

> **Regime-Dependent Off-Policy Evaluation: Identifiability, Coverage Boundaries, and Conformal-Gated Neural Calibration**  
> Peili Liang and Bin Wu

This snapshot contains the manuscript sources, neural conformal OPE (`CG-BAN-COPE`) code,
figure and table generators, curated aggregate result JSONs, and the compiled main and
supplementary PDFs. It excludes internal review records, logs, caches, credentials,
third-party raw market data, and event-level real-path tables that cannot be redistributed.

## Layout

- `paper/main-nn.md`: unique Markdown manuscript source.
- `paper/latex/nn/`: Elsevier `elsarticle` LaTeX sources (`main-nn.tex`, `main-nn-supp.tex`,
  `abstract.tex`, `body.tex`, `appendix-*.tex`, `tables/*.tex`, `elsarticle.cls`,
  `elsarticle-harv.bst`, and `refs.bib`).
- `paper/figures/nn/`: delivered 300 dpi figure PDFs/PNGs and provenance sidecar JSONs.
- `paper/tables/`: Markdown table sources, `number-sources.md`, and `m3-derived.json`.
- `paper/nn-evidence-map.md`, `paper/audit-m5.md`, `paper/citation-map-m4.md`: evidence and citation maps.
- `code/`: synthetic generators, estimators, `CG-BAN-COPE` neural conformal suite,
  table/figure generators, and verification audits.
- `results/`: curated aggregate JSONs (including Route A `amm_neural_branch_study.json`,
  `gym_sensor_pomdp_ope.json`, `auc_phase_transition_study.json`, and
  `neural_conformal_ope_self_test.json`); `real_data_replay*.json` are aggregate-only
  redactions with event rows and local input paths removed.
- `pdf/main-nn.pdf` (38 pp) and `pdf/main-nn-supp.pdf` (56 pp): compiled submission PDFs.
- `MANIFEST.sha256`: SHA256 digest of every file in this snapshot.
- `artifact-metadata.json`: file count, bytes, package versions, and expected audit counts.

## Environment

Python 3.12+ (CPU execution is sufficient; no GPU required) and TeX Live with `latexmk`/pdfLaTeX.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Verification & Reproduction

Verify integrity and run the read-only numeric/provenance audits from the snapshot root:

```bash
sha256sum -c MANIFEST.sha256
.venv/bin/python code/audit_numbers.py
.venv/bin/python code/audit_routeA_numbers.py --self-test
.venv/bin/python code/audit_routeA_numbers.py
```

Expected public audit outcomes:
- `audit_numbers.py`: **checked 200 ok 200 bad 0** (the 1 omitted check relative to the
  internal 201/201 audit is the event-level leave-one-episode-out calibration-support
  reconstruction, which requires the non-redistributable real-path event table; all
  aggregate real-path checks remain).
- `audit_routeA_numbers.py`: **4/4 self-test PASS** and **checked 1616 ok 1616 bad 0**.

To re-run the neural conformal OPE suite and rebuild tables/figures/LaTeX:

```bash
.venv/bin/python code/neural_conformal_ope.py --self-test
.venv/bin/python code/amm_neural_branch_study.py
.venv/bin/python code/gym_sensor_pomdp_ope.py
.venv/bin/python code/auc_phase_transition_study.py
.venv/bin/python code/build_tables.py
.venv/bin/python code/build_routeA_tables.py
.venv/bin/python code/make_nn_figures.py
.venv/bin/python code/make_nn_routeA_figures.py
.venv/bin/python code/latex_convert_nn.py
.venv/bin/python code/latex_postprocess_nn.py
```

## Manuscript Rebuild

```bash
cd paper/latex/nn
latexmk -pdf -interaction=nonstopmode -outdir=../../../results/build/main main-nn.tex
latexmk -pdf -interaction=nonstopmode -outdir=../../../results/build/supp main-nn-supp.tex
```

Expected page counts: main **38 pages**, supplement **56 pages** (0 error / 0 overfull / 0 warning / 0 undefined).

## Data Boundary

Raw Ethereum/Chainlink responses, Yahoo Finance caches, and derived event-level real-path
tables are not redistributed due to provider licensing terms. Users wishing to re-run the
real-path usage check locally must supply their own lawful data and credentials. No
credentials or private local paths are included in this repository.

## License

Code is released under the MIT License (`LICENSE`). Paper text, figures, and tables are
released under CC BY 4.0 (`LICENSE-CC-BY-4.0.txt`). Third-party raw data and event-level
real-path tables are excluded and remain subject to their original terms.
