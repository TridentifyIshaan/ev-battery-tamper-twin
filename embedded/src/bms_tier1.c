/**
 * @file bms_tier1.c
 * @brief Tier 1 BMS routines. See bms_tier1.h for the contract.
 */
#include "bms_tier1.h"

#include <math.h>
#include <stddef.h>

#define BMS_DT_MAX_S      (100.0f)
#define BMS_DT_FALLBACK_S (1.0f)
#define BMS_TAU_MIN_S     (1.0e-3f)
#define BMS_SEC_PER_HOUR  (3600.0f)

/* Default NMC OCV polynomial, identical to ECMParams.ocv_poly */
static const float32_t k_default_nmc_poly[BMS_OCV_POLY_LEN] = {
    -18.52f, 65.48f, -94.21f, 69.83f, -28.15f, 6.22f, 0.45f, 3.12f
};

static float32_t clampf(float32_t x, float32_t lo, float32_t hi)
{
    float32_t y = x;
    if (y < lo)
    {
        y = lo;
    }
    else if (y > hi)
    {
        y = hi;
    }
    else
    {
        /* within range */
    }
    return y;
}

static float32_t maxf(float32_t a, float32_t b)
{
    return (a > b) ? a : b;
}

static bool is_finitef(float32_t x)
{
    /* NaN fails every comparison; +/-inf fails the magnitude test */
    return (x == x) && (fabsf(x) <= 3.4e38f);
}

/* Analytic LFP OCV, identical to battery_loader.physics_m1.lfp_ocv */
static float32_t lfp_ocv(float32_t s)
{
    return 3.29f
        + (0.05f * (s - 0.5f))
        + (0.015f * tanhf((s - 0.62f) / 0.02f))
        - (0.55f * expf(-s / 0.035f))
        + (0.25f * expf(-(1.0f - s) / 0.03f));
}

bms_status_t bms_ecm_default_params(bms_ecm_params_t *params)
{
    bms_status_t st = BMS_ERR_NULL;
    if (params != NULL)
    {
        uint32_t k;
        params->r0_ohm = 0.025f;
        params->r1_ohm = 0.015f;
        params->c1_f = 1200.0f;
        params->r2_ohm = 0.020f;
        params->c2_f = 8000.0f;
        params->chemistry = BMS_CHEM_NMC;
        for (k = 0U; k < BMS_OCV_POLY_LEN; k++)
        {
            params->ocv_poly[k] = k_default_nmc_poly[k];
        }
        st = BMS_OK;
    }
    return st;
}

bms_status_t bms_ocv(const bms_ecm_params_t *params, float32_t soc, float32_t *ocv_v)
{
    bms_status_t st = BMS_ERR_NULL;
    if ((params != NULL) && (ocv_v != NULL))
    {
        const float32_t s = clampf(soc, 0.0f, 1.0f);
        if (params->chemistry == BMS_CHEM_LFP)
        {
            *ocv_v = lfp_ocv(s);
        }
        else
        {
            /* Horner evaluation, descending powers */
            float32_t acc = params->ocv_poly[0];
            uint32_t k;
            for (k = 1U; k < BMS_OCV_POLY_LEN; k++)
            {
                acc = (acc * s) + params->ocv_poly[k];
            }
            *ocv_v = acc;
        }
        st = BMS_OK;
    }
    return st;
}

bms_status_t bms_ecm_reset(bms_ecm_state_t *state)
{
    bms_status_t st = BMS_ERR_NULL;
    if (state != NULL)
    {
        state->v_rc1 = 0.0f;
        state->v_rc2 = 0.0f;
        st = BMS_OK;
    }
    return st;
}

bms_status_t bms_ecm_step(const bms_ecm_params_t *params, bms_ecm_state_t *state,
                          float32_t soc, float32_t current_a, float32_t dt_s,
                          float32_t *v_pred_v)
{
    bms_status_t st = BMS_ERR_NULL;
    if ((params != NULL) && (state != NULL) && (v_pred_v != NULL))
    {
        float32_t dt = dt_s;
        float32_t i_k = current_a;
        float32_t ocv = 0.0f;
        float32_t e1;
        float32_t e2;
        const float32_t tau1 = maxf(params->r1_ohm * params->c1_f, BMS_TAU_MIN_S);
        const float32_t tau2 = maxf(params->r2_ohm * params->c2_f, BMS_TAU_MIN_S);

        if ((!is_finitef(dt)) || (dt <= 0.0f) || (dt > BMS_DT_MAX_S))
        {
            dt = BMS_DT_FALLBACK_S;
        }
        if (!is_finitef(i_k))
        {
            i_k = 0.0f;
        }

        /* Exact zero-order-hold discretisation of each RC branch */
        e1 = expf(-dt / tau1);
        e2 = expf(-dt / tau2);
        state->v_rc1 = (state->v_rc1 * e1) + (params->r1_ohm * (1.0f - e1) * i_k);
        state->v_rc2 = (state->v_rc2 * e2) + (params->r2_ohm * (1.0f - e2) * i_k);

        st = bms_ocv(params, soc, &ocv);
        *v_pred_v = ocv + (i_k * params->r0_ohm) + state->v_rc1 + state->v_rc2;
    }
    return st;
}

bms_status_t bms_cusum_init(bms_cusum_t *cusum, float32_t target_mean, float32_t slack_k,
                            float32_t threshold_h, float32_t alpha_current_var)
{
    bms_status_t st = BMS_ERR_NULL;
    if (cusum != NULL)
    {
        if ((threshold_h <= 0.0f) || (slack_k < 0.0f) || (alpha_current_var < 0.0f))
        {
            st = BMS_ERR_RANGE;
        }
        else
        {
            cusum->target_mean = target_mean;
            cusum->base_slack_k = slack_k;
            cusum->threshold_h = threshold_h;
            cusum->alpha_current_var = alpha_current_var;
            cusum->s_pos = 0.0f;
            cusum->s_neg = 0.0f;
            st = BMS_OK;
        }
    }
    return st;
}

bms_status_t bms_cusum_reset(bms_cusum_t *cusum)
{
    bms_status_t st = BMS_ERR_NULL;
    if (cusum != NULL)
    {
        cusum->s_pos = 0.0f;
        cusum->s_neg = 0.0f;
        st = BMS_OK;
    }
    return st;
}

bms_status_t bms_cusum_update(bms_cusum_t *cusum, float32_t sample, float32_t current_sigma,
                              float32_t *statistic, bool *alarm)
{
    bms_status_t st = BMS_ERR_NULL;
    if ((cusum != NULL) && (statistic != NULL) && (alarm != NULL))
    {
        if (!is_finitef(sample))
        {
            st = BMS_ERR_RANGE;
        }
        else
        {
            float32_t k_eff = cusum->base_slack_k;
            float32_t dev;
            if (current_sigma >= 0.0f)
            {
                k_eff += cusum->alpha_current_var * current_sigma;
            }
            dev = sample - cusum->target_mean;
            cusum->s_pos = maxf(0.0f, (cusum->s_pos + dev) - k_eff);
            cusum->s_neg = maxf(0.0f, (cusum->s_neg - dev) - k_eff);
            *statistic = maxf(cusum->s_pos, cusum->s_neg);
            *alarm = (*statistic >= cusum->threshold_h);
            st = BMS_OK;
        }
    }
    return st;
}

bms_status_t bms_cusum_state_transition(bms_cusum_t *cusum, float32_t decay_factor)
{
    bms_status_t st = BMS_ERR_NULL;
    if (cusum != NULL)
    {
        if (decay_factor <= 0.0f)
        {
            st = bms_cusum_reset(cusum);
        }
        else
        {
            cusum->s_pos = maxf(0.0f, cusum->s_pos * decay_factor);
            cusum->s_neg = maxf(0.0f, cusum->s_neg * decay_factor);
            st = BMS_OK;
        }
    }
    return st;
}

bms_status_t bms_coulomb_init(bms_coulomb_t *cc, float32_t soc0, float32_t capacity_ah)
{
    bms_status_t st = BMS_ERR_NULL;
    if (cc != NULL)
    {
        if (capacity_ah <= 0.0f)
        {
            st = BMS_ERR_RANGE;
        }
        else
        {
            cc->soc = clampf(soc0, 0.0f, 1.0f);
            cc->capacity_ah = capacity_ah;
            st = BMS_OK;
        }
    }
    return st;
}

bms_status_t bms_coulomb_step(bms_coulomb_t *cc, float32_t current_a, float32_t dt_s)
{
    bms_status_t st = BMS_ERR_NULL;
    if (cc != NULL)
    {
        if ((!is_finitef(current_a)) || (!is_finitef(dt_s)) || (dt_s < 0.0f))
        {
            st = BMS_ERR_RANGE;
        }
        else
        {
            const float32_t d_soc = (current_a * dt_s) / (BMS_SEC_PER_HOUR * cc->capacity_ah);
            cc->soc = clampf(cc->soc + d_soc, 0.0f, 1.0f);
            st = BMS_OK;
        }
    }
    return st;
}

bms_status_t bms_pack_string_residual(const float32_t cell_v[], uint16_t n_cells,
                                      float32_t pack_v, float32_t current_a,
                                      float32_t busbar_r_ohm, float32_t tol_v,
                                      float32_t *residual_v, bool *violated)
{
    bms_status_t st = BMS_ERR_NULL;
    if ((cell_v != NULL) && (residual_v != NULL) && (violated != NULL))
    {
        if (n_cells == 0U)
        {
            st = BMS_ERR_RANGE;
        }
        else
        {
            /* Kahan summation keeps float32 error well under 1 mV for ~200 cells */
            float32_t sum = 0.0f;
            float32_t comp = 0.0f;
            uint16_t c;
            for (c = 0U; c < n_cells; c++)
            {
                const float32_t y = cell_v[c] - comp;
                const float32_t t = sum + y;
                comp = (t - sum) - y;
                sum = t;
            }
            *residual_v = (pack_v - sum) - (current_a * busbar_r_ohm);
            *violated = (fabsf(*residual_v) > tol_v);
            st = BMS_OK;
        }
    }
    return st;
}
