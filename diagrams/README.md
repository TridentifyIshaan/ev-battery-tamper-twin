# Architecture diagram set

The full system on one page is unreadable once it is printed. This directory
splits it up: an **overview sheet** where each major block is reduced to a
number, and one **detail sheet per number**, each sized for a single printed
page.

| Sheet | Block | What it covers |
|---|---|---|
| [`00-overview.png`](00-overview.png) | — | the whole data path, blocks reduced to numbers |
| [`01-secure-ingestion.png`](01-secure-ingestion.png) | **1** | L0 — signatures, replay window, mTLS, plane separation |
| [`02-preprocessing.png`](02-preprocessing.png) | **2** | L1 — normalisation, resampling, engineered features |
| [`03-m1-physics-chemistry.png`](03-m1-physics-chemistry.png) | **3** | M1 — M1a electrochemical, M1b thermal, M1c kinetics, consistency vector |
| [`04-m2-data-driven.png`](04-m2-data-driven.png) | **4** | M2 — model families, selection rule, no-online-learning rule |
| [`05-m3-fusion.png`](05-m3-fusion.png) | **5** | M3 — the three fusion strategies compared |
| [`06-m4-provenance.png`](06-m4-provenance.png) | **6** | M4 — genuine vs. fabricated, signature table, ambiguous class |
| [`07a-m6-repair.png`](07a-m6-repair.png) | **7a** | M6 — physics-constrained reconstruction of corrupted windows |
| [`07b-m5-diagnosis.png`](07b-m5-diagnosis.png) | **7b** | M5 — SHAP plus physics-parameter attribution |
| [`08-cloud-platform.png`](08-cloud-platform.png) | **8** | L5 — audit log, role separation, consoles |
| [`09-attack-simulator.png`](09-attack-simulator.png) | **S** | the offline harness that labels data for sheet 6 |

Stage numbers run 1–8, with 7 split into 7a (repair) and 7b (diagnosis),
because M5 and M6 are siblings rather than a sequence.

## Reading and printing

- [`architecture-sheets.docx`](architecture-sheets.docx) — the whole set as an
  editable Word document, one sheet per landscape page, with a contents page
  and an editable heading and note above each diagram.
- [`print.html`](print.html) — self-contained printable page, vector quality.
  File → Print → **A4 landscape**, background graphics **on**; "Save as PDF"
  from the same dialog gives the set as one file.

## Rebuilding

```
sh diagrams/build.sh
```

That runs three steps:

1. `make_diagrams.py` draws the sheets into `svg/` and writes `print.html`
2. headless Chrome rasterises `svg/*.svg` into the 2× PNGs beside this file
3. `build_docx.js` rebuilds the Word document from those PNGs

The PNGs are the artefacts the repository carries; `svg/` holds build
intermediates and is gitignored, so nothing is stored twice. Edit
[`make_diagrams.py`](make_diagrams.py) rather than any generated file — boxes
grow to fit their text and each sheet trims to its content, so adding a line
does not require re-measuring the layout.

The Word step needs the `docx` npm package once: `cd diagrams && npm install docx`.
