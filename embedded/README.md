# Tier 1 embedded C (P2)

Portable C99 port of the routines the 3-tier deployment model puts on the BMS ECU:

| C function | Python reference | Purpose |
| :--- | :--- | :--- |
| `bms_ecm_step` / `bms_ocv` | `physics_m1.M1Model.predict_voltage`, `ECMParams.ocv`, `lfp_ocv` | Recursive 2RC Thévenin observer, NMC polynomial or LFP plateau OCV |
| `bms_cusum_update` / `bms_cusum_state_transition` | `fusion_m3.CUSUMDetector` | Adaptive two-sided CUSUM, Drive/Charge/Park gating |
| `bms_coulomb_step` | Coulomb counting in `repair_m6` | SOC integration with clamp |
| `bms_pack_string_residual` | `pack_m1.evaluate_pack_consistency` (invariant 1) | Series-string sum check |

## Build and verify on a host

```bash
make -C embedded test
```

The test replays golden vectors written by the Python reference (`embedded/tools/gen_golden.py`, stored in `test/golden/`). Measured on the host (float32 C vs float64 Python):

| Check | Max error |
| :--- | :--- |
| 2RC observer, NMC, 600 samples incl. a 250 s data gap | 1.4 µV |
| 2RC observer, LFP, 600 samples | 0.5 µV |
| CUSUM statistic, 80 samples incl. a state-transition reset | 1e-5 (alarms identical) |
| 96-cell string residual | 20 µV |

Regenerate the vectors after changing the Python reference with `make -C embedded golden PYTHON=.venv/bin/python`.

## Footprint

| Build | `.text` | `.data` + `.bss` |
| :--- | ---: | ---: |
| clang, `thumbv7em` Cortex-M7, `-Os`, hard-float (object only, libm stubbed) | 1,592 B | 0 B |
| Apple clang host, `-O2` | 1,616 B | 0 B |

All state is caller-owned: `bms_ecm_params_t` 56 B, `bms_ecm_state_t` 8 B, `bms_cusum_t` 24 B, `bms_coulomb_t` 8 B per instance. One observer + one CUSUM per cell for a 192-cell pack is about 7.5 KB of RAM if parameters are shared. `expf`, `tanhf` and `fabsf` come from the target libm and are not counted above.

These numbers are **not** from the target. The Infineon AURIX TC397 (TriCore) figure in the roadmap needs a TriCore toolchain, which is not available here (see below).

## Coding rules followed

Written to MISRA C:2012 conventions but **not formally checked**: fixed-width types, no dynamic memory, no recursion, no stdio in the library, braces on every branch, explicit `else` terminators, `f`-suffixed float literals, pointer validation with status codes, and no use of `NaN` comparisons except the explicit finiteness guard. The host build uses `-Wall -Wextra -Wpedantic -Wconversion -Wshadow -Wcast-qual -Werror` and is warning-free. Keep `-fno-fast-math`: the Kahan summation in `bms_pack_string_residual` and the finiteness guard both depend on IEEE semantics.

Expected checker findings:
- Rule 15.5 (single point of exit) and Directive 4.6 (sized types, via the `float32_t` typedef) are followed and should not fire.
- Rule 21.x: `<math.h>` functions (`expf`, `tanhf`, `fabsf`) are used. Most ASIL projects accept these from a qualified libm; otherwise replace them with table lookups.

## Still needs the project owner

1. **Target build and footprint on AURIX TC397.** Needs a TriCore compiler (HighTec `tricore-elf-gcc`, TASKING VX or Green Hills). Build `src/bms_tier1.c` with the project's flags and report `.text/.data/.bss` from the linker map, libm included.
2. **Timing.** Measure worst-case execution time of one `bms_ecm_step` + `bms_cusum_update` per cell on the target (e.g. with the TC3xx STM timer) against the 10–50 ms task budget.
3. **Formal MISRA check.** Run a qualified checker (Polyspace, PC-lint Plus, Helix QAC or Cppcheck Premium) and record the deviations.
4. **ISO 26262.** ASIL decomposition, tool qualification and unit-test coverage targets are project decisions outside this repository.
