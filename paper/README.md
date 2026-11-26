# Research paper (LaTeX source)

```bash
python3 paper/export_figures.py   # figure files and all tables, from the saved outputs
cd paper && for f in supplement main supplement; do tectonic --keep-intermediates $f.tex; done   # the two files cross-reference each other (xr)
```

- `main.tex` is the paper (IEEEtran) and `supplement.tex` its supplementary material; `main.tex` refers to supplement
  tables and sections through `xr`, so build the supplement first. Every statement about the method and every number must match the code in
  `src/battery_loader` and the saved outputs under `outputs/`; where the paper describes something the code does
  not do yet, it says so.
- `figures/` holds one file per figure: the diagrams as vector PDF (drawn by the SVG functions in
  `scratch/build_research_paper.py`) and the plots copied from `outputs/`. No figure is cropped from a page, so
  extracting text from `main.pdf` shows only the paper's own text.
- The `*_table.tex` files are generated from the saved outputs; do not edit them by hand:
  primary protocol (Draft 12): `ekf_table.tex` (`outputs/m3_ekf_sweep/`), `primary_table.tex` and
  `negative_control_table.tex` (`outputs/m3_primary/`, `outputs/m3_drive/`), `drive_table.tex` (`outputs/m3_drive/`),
  `long_drift_table.tex` and `tierc_life_table.tex` (`outputs/m3_long/`), `diagnosis_table.tex`, `repair_table.tex` and
  `adaptive_fused_table.tex` (`outputs/m5_m6_onset_free/`), `string_fused_table.tex` (`outputs/m3_string/`),
  `unknown_table.tex` (`outputs/m5_unknown/`), `few_shot_table.tex` (`outputs/m2_few_shot/`); stored-cycle tables in the
  supplement: `auc_table.tex` (`outputs/m3_v2/`), `onset_table.tex` (`outputs/m3_onset/`), `baseline_table.tex`
  (`outputs/m3_baselines/`), `persistent_table.tex` (`outputs/m3_persistent/`) and `persistent_runs_table.tex`
  (`outputs/m3_persistent_runs/`).
- Style rules: IEEE format, no notebook names in the text, no em or en dashes, only plots made by notebooks
  (diagrams may be drawn), and tables inside `adjustbox` so their borders fit the column.
- Each finished version is also saved as a PDF in `Ref Docs/Research Paper Drafts/` (Draft 7 is the first LaTeX
  build after the faculty review of Draft 6).
