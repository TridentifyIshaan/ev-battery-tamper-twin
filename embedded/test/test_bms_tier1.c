/* Host-side regression test: replays golden vectors produced by the Python reference. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bms_tier1.h"

#define MAX_ROWS 1024
#define MAX_COLS 128

static int failures = 0;

static int read_csv(const char *path, double rows[][MAX_COLS], int *ncols)
{
    FILE *f = fopen(path, "r");
    char line[8192];
    int n = 0;
    if (f == NULL)
    {
        fprintf(stderr, "cannot open %s\n", path);
        exit(2);
    }
    while ((fgets(line, sizeof line, f) != NULL) && (n < MAX_ROWS))
    {
        char *tok;
        int c = 0;
        if (line[0] == '#')
        {
            continue;
        }
        for (tok = strtok(line, ","); (tok != NULL) && (c < MAX_COLS); tok = strtok(NULL, ","))
        {
            rows[n][c++] = strtod(tok, NULL);
        }
        *ncols = c;
        n++;
    }
    fclose(f);
    return n;
}

static void check(const char *what, double got, double want, double tol)
{
    if (fabs(got - want) > tol)
    {
        fprintf(stderr, "FAIL %s: got %.9g want %.9g (tol %.3g)\n", what, got, want, tol);
        failures++;
    }
}

static double rows[MAX_ROWS][MAX_COLS];

static void test_ecm(const char *dir, const char *chem, bms_chemistry_t ct,
                     float r0, float r1, float c1, float r2, float c2)
{
    char path[512];
    int ncols = 0;
    int n;
    int k;
    double max_err = 0.0;
    bms_ecm_params_t p;
    bms_ecm_state_t s;

    snprintf(path, sizeof path, "%s/ecm_%s.csv", dir, chem);
    n = read_csv(path, rows, &ncols);
    (void)bms_ecm_default_params(&p);
    p.r0_ohm = r0; p.r1_ohm = r1; p.c1_f = c1; p.r2_ohm = r2; p.c2_f = c2; p.chemistry = ct;
    (void)bms_ecm_reset(&s);
    for (k = 0; k < n; k++)
    {
        float v = 0.0f;
        (void)bms_ecm_step(&p, &s, (float)rows[k][0], (float)rows[k][1], (float)rows[k][2], &v);
        if (fabs(v - rows[k][3]) > max_err)
        {
            max_err = fabs(v - rows[k][3]);
        }
    }
    check(chem, max_err, 0.0, 2e-4); /* float32 vs float64 reference: < 0.2 mV */
    printf("ecm_%s: %d samples, max |V_c - V_py| = %.3g V\n", chem, n, max_err);
}

static void test_cusum(const char *dir)
{
    char path[512];
    int ncols = 0;
    int n;
    int k;
    int alarm_mismatch = 0;
    double max_err = 0.0;
    bms_cusum_t c;

    snprintf(path, sizeof path, "%s/cusum.csv", dir);
    n = read_csv(path, rows, &ncols);
    (void)bms_cusum_init(&c, 0.0f, 1.2f, 4.5f, 0.15f);
    for (k = 0; k < n; k++)
    {
        float stat = 0.0f;
        bool alarm = false;
        if (rows[k][2] > 0.5)
        {
            (void)bms_cusum_state_transition(&c, 0.0f);
        }
        (void)bms_cusum_update(&c, (float)rows[k][0], (float)rows[k][1], &stat, &alarm);
        if (fabs(stat - rows[k][3]) > max_err)
        {
            max_err = fabs(stat - rows[k][3]);
        }
        /* Alarm must match unless the statistic sits within float32 rounding of H */
        if ((alarm != (rows[k][4] > 0.5)) && (fabs(rows[k][3] - 4.5) > 1e-4))
        {
            alarm_mismatch++;
        }
    }
    check("cusum statistic", max_err, 0.0, 1e-4);
    check("cusum alarms", alarm_mismatch, 0.0, 0.0);
    printf("cusum: %d samples, max |S_c - S_py| = %.3g\n", n, max_err);
}

static void test_pack(const char *dir)
{
    char path[512];
    int ncols = 0;
    float cells[96];
    float resid = 0.0f;
    bool violated = false;
    int c;

    snprintf(path, sizeof path, "%s/pack.csv", dir);
    (void)read_csv(path, rows, &ncols);
    for (c = 0; c < 96; c++)
    {
        cells[c] = (float)rows[0][3 + c];
    }
    (void)bms_pack_string_residual(cells, 96U, (float)rows[0][0], (float)rows[0][1],
                                   (float)rows[0][2], 0.05f, &resid, &violated);
    /* pack value is ~346 V in float32 (ulp ~30 uV) */
    check("pack residual", resid, -0.15, 1e-3);
    check("pack violated", violated ? 1.0 : 0.0, 1.0, 0.0);
    printf("pack: residual = %+.5f V (expected -0.15000), violated=%d\n", resid, (int)violated);
}

static void test_guards(void)
{
    float v;
    bool a;
    bms_cusum_t c;
    bms_coulomb_t cc;
    check("null ecm", bms_ecm_step(NULL, NULL, 0.5f, 0.0f, 1.0f, &v), BMS_ERR_NULL, 0.0);
    check("bad cusum H", bms_cusum_init(&c, 0.0f, 1.0f, 0.0f, 0.0f), BMS_ERR_RANGE, 0.0);
    (void)bms_cusum_init(&c, 0.0f, 1.0f, 4.0f, 0.0f);
    check("nan sample", bms_cusum_update(&c, NAN, -1.0f, &v, &a), BMS_ERR_RANGE, 0.0);
    check("bad capacity", bms_coulomb_init(&cc, 0.5f, 0.0f), BMS_ERR_RANGE, 0.0);
    (void)bms_coulomb_init(&cc, 0.5f, 2.0f);
    (void)bms_coulomb_step(&cc, -2.0f, 1800.0f); /* -1 Ah of 2 Ah */
    check("coulomb soc", cc.soc, 0.0, 1e-6);
    (void)bms_coulomb_step(&cc, -2.0f, 10.0f);
    check("coulomb clamp", cc.soc, 0.0, 0.0);
}

int main(int argc, char **argv)
{
    const char *dir = (argc > 1) ? argv[1] : "test/golden";
    test_ecm(dir, "nmc", BMS_CHEM_NMC, 0.0125f, 0.0084f, 184.0f, 0.0152f, 942.0f);
    test_ecm(dir, "lfp", BMS_CHEM_LFP, 0.0180f, 0.0110f, 240.0f, 0.0210f, 1200.0f);
    test_cusum(dir);
    test_pack(dir);
    test_guards();
    if (failures != 0)
    {
        printf("%d FAILURE(S)\n", failures);
        return 1;
    }
    printf("ALL TIER 1 GOLDEN TESTS PASSED\n");
    return 0;
}
