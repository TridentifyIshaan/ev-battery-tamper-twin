/**
 * @file bms_tier1.h
 * @brief Tier 1 (on-chip BMS ECU) routines ported from the Python reference.
 *
 * - 2RC Thevenin ECM observer step  (battery_loader.physics_m1.M1Model.predict_voltage)
 * - Adaptive two-sided CUSUM         (battery_loader.fusion_m3.CUSUMDetector)
 * - Coulomb counter with SOC clamp
 * - Series-string sum residual       (battery_loader.pack_m1, invariant 1)
 *
 * Design rules (MISRA C:2012 oriented):
 * - C99, fixed-width types only, single-precision float (TC3xx / S32K3 FPU).
 * - No dynamic memory, no recursion, no stdio, all state in caller-owned structs.
 * - Every function returns a bms_status_t and validates its pointers / inputs.
 * - Sign convention as the Python reference: discharge current is negative,
 *   V_terminal = OCV + I*R0 + V_RC1 + V_RC2.
 */
#ifndef BMS_TIER1_H
#define BMS_TIER1_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef float float32_t;

typedef enum
{
    BMS_OK = 0,
    BMS_ERR_NULL = 1,
    BMS_ERR_RANGE = 2
} bms_status_t;

typedef enum
{
    BMS_CHEM_NMC = 0,
    BMS_CHEM_LFP = 1
} bms_chemistry_t;

/** Number of OCV polynomial coefficients (7th order, descending powers). */
#define BMS_OCV_POLY_LEN (8U)

/** Frozen 2RC ECM parameters (calibrated offline on trusted data). */
typedef struct
{
    float32_t r0_ohm;
    float32_t r1_ohm;
    float32_t c1_f;
    float32_t r2_ohm;
    float32_t c2_f;
    bms_chemistry_t chemistry;
    float32_t ocv_poly[BMS_OCV_POLY_LEN]; /**< NMC OCV(SOC), descending powers */
} bms_ecm_params_t;

/** Recursive 2RC observer state. */
typedef struct
{
    float32_t v_rc1;
    float32_t v_rc2;
} bms_ecm_state_t;

/** Adaptive two-sided CUSUM configuration and registers. */
typedef struct
{
    float32_t target_mean;
    float32_t base_slack_k;
    float32_t threshold_h;
    float32_t alpha_current_var;
    float32_t s_pos;
    float32_t s_neg;
} bms_cusum_t;

/** Coulomb counter. */
typedef struct
{
    float32_t soc;            /**< state of charge, 0..1 */
    float32_t capacity_ah;    /**< usable capacity */
} bms_coulomb_t;

/* ---- ECM / OCV ------------------------------------------------------- */

/** Default parameters matching battery_loader.physics_m1.ECMParams(). */
bms_status_t bms_ecm_default_params(bms_ecm_params_t *params);

/** OCV(SOC) for the configured chemistry; SOC is clamped to [0, 1]. */
bms_status_t bms_ocv(const bms_ecm_params_t *params, float32_t soc, float32_t *ocv_v);

/** Reset observer polarisation states to zero. */
bms_status_t bms_ecm_reset(bms_ecm_state_t *state);

/**
 * Advance the 2RC observer by one sample and return the predicted terminal voltage.
 * dt_s outside (0, 100] or non-finite is replaced by 1 s, as in the Python reference.
 */
bms_status_t bms_ecm_step(const bms_ecm_params_t *params, bms_ecm_state_t *state,
                          float32_t soc, float32_t current_a, float32_t dt_s,
                          float32_t *v_pred_v);

/* ---- CUSUM ----------------------------------------------------------- */

bms_status_t bms_cusum_init(bms_cusum_t *cusum, float32_t target_mean, float32_t slack_k,
                            float32_t threshold_h, float32_t alpha_current_var);

bms_status_t bms_cusum_reset(bms_cusum_t *cusum);

/**
 * Ingest one sample. Slack adapts to drive transients: K = K0 + alpha * sigma_I.
 * Pass current_sigma < 0 to use the base slack only.
 */
bms_status_t bms_cusum_update(bms_cusum_t *cusum, float32_t sample, float32_t current_sigma,
                              float32_t *statistic, bool *alarm);

/**
 * Operating-state transition gating (Drive / Charge / Park). decay_factor <= 0
 * resets the registers, otherwise both registers are multiplied by it.
 */
bms_status_t bms_cusum_state_transition(bms_cusum_t *cusum, float32_t decay_factor);

/* ---- Coulomb counting ------------------------------------------------ */

bms_status_t bms_coulomb_init(bms_coulomb_t *cc, float32_t soc0, float32_t capacity_ah);

/** soc += I * dt / (3600 * capacity), clamped to [0, 1]. */
bms_status_t bms_coulomb_step(bms_coulomb_t *cc, float32_t current_a, float32_t dt_s);

/* ---- Pack string-sum invariant --------------------------------------- */

/**
 * residual = V_pack - sum(V_cell[0..n_cells-1]) - I * R_busbar.
 * *violated is true when |residual| > tol_v.
 */
bms_status_t bms_pack_string_residual(const float32_t cell_v[], uint16_t n_cells,
                                      float32_t pack_v, float32_t current_a,
                                      float32_t busbar_r_ohm, float32_t tol_v,
                                      float32_t *residual_v, bool *violated);

#ifdef __cplusplus
}
#endif

#endif /* BMS_TIER1_H */
