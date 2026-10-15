# C port of the core routines (P2)

Portable C99 port of the physics and detection routines, verified against the Python reference:

| C function | Python reference | Purpose |
| :--- | :--- | :--- |
| `bms_ecm_step` / `bms_ocv` | `physics_m1.M1Model.predict_voltage`, `ECMParams.ocv`, `lfp_ocv` | Recursive 2RC Thévenin observer, NMC polynomial or LFP plateau OCV |
| `bms_cusum_update` / `bms_cusum_state_transition` | `fusion_m3.CUSUMDetector` | Adaptive two-sided CUSUM, Drive/Charge/Park gating |
| `bms_coulomb_step` | Coulomb counting in `repair_m6` | SOC integration with clamp |
| `bms_pack_string_residual` | `pack_m1.evaluate_pack_consistency` (invariant 1) | Series-string sum check |

## Build and test

```bash
make -C embedded test
```

The test replays golden vectors written by the Python reference (`embedded/tools/gen_golden.py`, stored in `test/golden/`). Results (float32 C vs float64 Python):

| Check | Max error |
| :--- | :--- |
| 2RC observer, NMC, 600 samples incl. a 250 s data gap | 1.4 µV |
| 2RC observer, LFP, 600 samples | 0.5 µV |
| CUSUM statistic, 80 samples incl. a state-transition reset | 1e-5 (alarms identical) |
| 96-cell string residual | 20 µV |

Regenerate the vectors after changing the Python reference with `make -C embedded golden PYTHON=.venv/bin/python`.

## Size and coding rules

The compiled object is about 1.6 KB with no static RAM. All state is caller-owned: `bms_ecm_params_t` 56 B, `bms_ecm_state_t` 8 B, `bms_cusum_t` 24 B, `bms_coulomb_t` 8 B per instance.

No dynamic memory, no recursion, no stdio in the library, fixed-width types, braces on every branch, and every function validates its pointers and returns a status code. The build uses `-Wall -Wextra -Wpedantic -Wconversion -Wshadow -Wcast-qual -Werror` and is warning-free. Keep `-fno-fast-math`: the Kahan summation in `bms_pack_string_residual` and the finiteness guard both depend on IEEE semantics.
