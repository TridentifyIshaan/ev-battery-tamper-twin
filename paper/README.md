# Research paper (LaTeX source)

```bash
python3 paper/export_figures.py   # figure files and the AUC table, from the saved outputs
cd paper && tectonic main.tex     # writes paper/main.pdf (brew install tectonic librsvg)
```

- `main.tex` is the paper (IEEEtran). Every statement about the method and every number must match the code in
  `src/battery_loader` and the saved outputs under `outputs/`; where the paper describes something the code does
  not do yet (for example the SoH gate), it says so.
- `figures/` holds one file per figure: the diagrams as vector PDF (drawn by the SVG functions in
  `scratch/build_research_paper.py`) and the plots copied from `outputs/`. No figure is cropped from a page, so
  extracting text from `main.pdf` shows only the paper's own text.
- `auc_table.tex` is generated from `outputs/m3_v2/m3_v2_test_detection.csv`; do not edit it by hand.
