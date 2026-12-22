#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <ctype.h>
#include "data_type.h"
#include "config.h"
#include "data_struct.h"
#include "load.h"
#include "store.h"
#include "kernel.h"
#include "tiling.h"

static RAB_format RAB;
static WTB_format WTB;
static registers_format REG;
static bf16 golden[N_TOKEN][D_MODEL];

static int file_exists(const char *path)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return 0;
    fclose(fp);
    return 1;
}

static int is_hex_bf16_token(const char *tok)
{
    size_t len = strlen(tok);
    if (len == 0) return 0;

    if (len > 2 && tok[0] == '0' && (tok[1] == 'x' || tok[1] == 'X')) {
        for (size_t i = 2; i < len; i++) {
            if (!isxdigit((unsigned char)tok[i])) return 0;
        }
        return 1;
    }

    if (len == 4) {
        for (size_t i = 0; i < 4; i++) {
            if (!isxdigit((unsigned char)tok[i])) return 0;
        }
        return 1;
    }

    return 0;
}

/* Doc file golden (.txt hex BF16) hoac file weight (hex BF16 / float thap phan).
 * Tu dong bo qua dong trong va chu thich bat dau bang '//' hoac '#'. */
static long load_hex(const char *path, bf16 *dst, long max_n)
{
    FILE *fp = fopen(path, "r");
    if (!fp) {
        perror(path);
        return -1;
    }

    long n = 0;
    char line[4096];
    while (n < max_n && fgets(line, sizeof(line), fp)) {
        char *c1 = strstr(line, "//");
        if (c1) *c1 = '\0';
        char *c2 = strchr(line, '#');
        if (c2) *c2 = '\0';

        char *p = line;
        while (n < max_n) {
            while (*p && (isspace((unsigned char)*p) || *p == ',')) p++;
            if (*p == '\0') break;

            char *start = p;
            while (*p && !isspace((unsigned char)*p) && *p != ',') p++;
            char saved = *p;
            *p = '\0';

            if (is_hex_bf16_token(start)) {
                dst[n++].bits = (uint16_t)strtoul(start, NULL, 16);
            } else {
                dst[n++] = fp32_to_bf16(strtof(start, NULL));
            }

            if (saved == '\0') break;
            p++;
        }
    }

    fclose(fp);
    return n;
}

static void make_test_name(const char *dir, char *out, size_t out_sz)
{
    size_t len = strlen(dir);
    while (len > 0 && (dir[len - 1] == '/' || dir[len - 1] == '\\')) len--;

    const char *base = dir;
    for (size_t i = 0; i < len; i++) {
        if (dir[i] == '/' || dir[i] == '\\') base = dir + i + 1;
    }
    size_t blen = (size_t)((dir + len) - base);

    if (blen == 0 || (blen == 1 && base[0] == '.') ||
        (blen == 4 && strncmp(base, "data", 4) == 0)) {
        snprintf(out, out_sz, "attn.norm.out");
    } else {
        snprintf(out, out_sz, "%.*s_attn.norm.out", (int)blen, base);
    }
}

static int evaluate_golden(
    int n_tok,
    long *out_exact,
    long *out_mismatch,
    long *out_nonfin,
    double *out_rmse_rms
)
{
    long all = (long)n_tok * D_MODEL;
    double sum_g2 = 0.0;
    long n_g = 0;
    for (int t = 0; t < n_tok; t++) {
        for (int j = 0; j < D_MODEL; j++) {
            double val_g = (double)bf16_to_fp32(golden[t][j]);
            if (isfinite(val_g)) {
                sum_g2 += val_g * val_g;
                n_g++;
            }
        }
    }
    double rms_g = (n_g > 0) ? sqrt(sum_g2 / (double)n_g) : 0.0;
    double atol  = 1e-3 * rms_g;
    double rtol  = 1.0 / 64.0; /* 2^-6 (~2 ulp BF16) */

    long exact = 0, mismatch = 0, nonfin = 0, n_valid = 0;
    double sum_e2 = 0.0;
    for (int t = 0; t < n_tok; t++) {
        for (int j = 0; j < D_MODEL; j++) {
            if (RAB.o_nx[t][j].bits == golden[t][j].bits) {
                exact++;
            }

            double val_c = (double)bf16_to_fp32(RAB.o_nx[t][j]);
            double val_g = (double)bf16_to_fp32(golden[t][j]);
            if (!isfinite(val_c) || !isfinite(val_g)) {
                nonfin++;
                mismatch++;
                continue;
            }

            double err = fabs(val_c - val_g);
            double tol = atol + rtol * fabs(val_g);
            sum_e2 += err * err;
            n_valid++;

            if (err > tol) {
                mismatch++;
            }
        }
    }

    double rmse = (n_valid > 0) ? sqrt(sum_e2 / (double)n_valid) : 0.0;
    double rmse_rms;
    if (nonfin > 0) {
        rmse_rms = NAN;
    } else if (rms_g > 0.0) {
        rmse_rms = rmse / rms_g;
    } else {
        rmse_rms = (rmse == 0.0) ? 0.0 : INFINITY;
    }

    int pass = (nonfin == 0)
            && ((long long)mismatch * 100LL <= (long long)all)
            && (rmse_rms <= 1e-2);

    if (out_exact)    *out_exact    = exact;
    if (out_mismatch) *out_mismatch = mismatch;
    if (out_nonfin)   *out_nonfin   = nonfin;
    if (out_rmse_rms) *out_rmse_rms = rmse_rms;
    return pass;
}

static int run_tiling_dse(const char *dir)
{
    char in_file[320], ref_file[320], w_file[320];
    snprintf(in_file,  sizeof(in_file),  "%s/attn.hc_pre.y.txt", dir);
    snprintf(ref_file, sizeof(ref_file), "%s/attn.norm.out.txt", dir);
    snprintf(w_file,   sizeof(w_file),   "%s/w_norm.txt", dir);

    long max_all = (long)N_TOKEN * D_MODEL;
    long n_in  = load_hex(in_file,  (bf16 *)RAB.i_x_A, max_all);
    long n_ref = load_hex(ref_file, (bf16 *)golden,    max_all);
    if (n_in <= 0 || n_ref <= 0 || n_in != n_ref || (n_in % D_MODEL) != 0) {
        fprintf(stderr, "Loi file input/golden trong %s\n", dir);
        return 0;
    }

    int n_tok = (int)(n_in / D_MODEL);
    long nw = load_hex(w_file, (bf16 *)WTB.w_norm, n_in);
    if (nw == D_MODEL) {
        for (int t = 1; t < n_tok; t++) {
            memcpy(WTB.w_norm[t], WTB.w_norm[0], sizeof(WTB.w_norm[0]));
        }
    } else if (nw < n_in) {
        fprintf(stderr, "Thieu hoac loi file w_norm: %s\n", w_file);
        return 0;
    }

    const TileConfig configs[] = {
        { "A_NoTile_1024x4096",    n_tok, D_MODEL, 0, 1 },
        { "B1_Tok1_NoReuseW",      1,     D_MODEL, 0, 0 },
        { "B2_Tok1_ReuseW",        1,     D_MODEL, 0, 1 },
        { "C_Tok16_ReuseW",        16,    D_MODEL, 0, 1 },
        { "D_2D_1x256_1Pass",      1,     256,     0, 1 },
        { "E1_2D_1x256_2Pass_W",   1,     256,     1, 1 },
        { "E2_2D_1x256_2Pass_NoW", 1,     256,     1, 0 },
    };
    int n_cfg = (int)(sizeof(configs) / sizeof(configs[0]));

    printf("=== SO SANH CAC PHUONG AN TILING RMSNORM (%s: %d x %d) ===\n",
           dir, n_tok, D_MODEL);
    printf("%-22s | %9s | %11s | %8s | %8s | %8s | %8s | %8s | %8s | %s\n",
           "Phuong an", "SRAM(KB)", "FP32 Ops", "Compute", "ReadCall", "WrCall",
           "Rd(MB)", "Wr(MB)", "Tot(MB)", "Verify");
    printf("-----------------------+-----------+-------------+----------+----------+----------+----------+----------+----------+----------------\n");

    const double MB = 1024.0 * 1024.0;
    int all_pass = 1;
    long total_mismatch = 0;
    long total_samples = 0;

    for (int i = 0; i < n_cfg; i++) {
        PerfStats st;
        memset(RAB.o_nx, 0, sizeof(RAB.o_nx));
        run_rmsnorm_tiled(&RAB, &WTB, n_tok, NORM_EPS, &configs[i], &st);

        long exact = 0, mismatch = 0, nonfin = 0;
        double rmse_rms = 0.0;
        int ok = evaluate_golden(n_tok, &exact, &mismatch, &nonfin, &rmse_rms);
        if (!ok) all_pass = 0;
        total_mismatch += mismatch;
        total_samples  += n_in;

        double sram_kb = (double)st.sram_bytes / 1024.0;
        double rd_mb   = (double)st.bytes_read  / MB;
        double wr_mb   = (double)st.bytes_write / MB;

        printf("%-22s | %9.1f | %11lld | %8lld | %8lld | %8lld | %8.4f | %8.4f | %8.4f | %s (mm=%ld)\n",
               configs[i].name,
               sram_kb,
               st.fp32_ops,
               st.compute_calls,
               st.read_calls,
               st.write_calls,
               rd_mb,
               wr_mb,
               rd_mb + wr_mb,
               ok ? "PASS" : "FAIL",
               mismatch);
    }

    printf("\nTEST rmsnorm_tiling_dse %s mismatches=%ld samples=%ld\n",
           all_pass ? "PASS" : "FAIL", total_mismatch, total_samples);
    return all_pass;
}

static int run_layer(
    const char *in_file,
    const char *w_file,
    const char *ref_file,
    const char *out_file,
    const char *test_name,
    long *out_mismatch,
    long *out_samples
)
{
    long max_all = (long)N_TOKEN * D_MODEL;

    long n_in  = load_hex(in_file, (bf16 *)RAB.i_x_A, max_all);
    long n_ref = load_hex(ref_file, (bf16 *)golden, max_all);
    if (n_in <= 0 || n_ref <= 0 || n_in != n_ref || (n_in % D_MODEL) != 0) {
        fprintf(stderr, "Loi file input/golden: %s (%ld), %s (%ld)\n",
                in_file, n_in, ref_file, n_ref);
        if (out_mismatch) *out_mismatch = max_all;
        if (out_samples)  *out_samples  = max_all;
        printf("TEST %s FAIL mismatches=%ld samples=%ld\n",
               test_name, max_all, max_all);
        return 0;
    }

    long all = n_in;
    int n_tok = (int)(all / D_MODEL);

    long nw = load_hex(w_file, (bf16 *)WTB.w_norm, all);
    if (nw == D_MODEL) {
        for (int t = 1; t < n_tok; t++) {
            memcpy(WTB.w_norm[t], WTB.w_norm[0], sizeof(WTB.w_norm[0]));
        }
    } else if (nw < all) {
        fprintf(stderr, "Loi file w_norm (%s): doc duoc %ld gia tri (can %d hoac %ld)\n",
                w_file, nw, D_MODEL, all);
        if (out_mismatch) *out_mismatch = all;
        if (out_samples)  *out_samples  = all;
        printf("TEST %s FAIL mismatches=%ld samples=%ld\n",
               test_name, all, all);
        return 0;
    }

    /* Chay khoi RMSnorm: Cast_fp32 -> RMSnorm -> Element-wise Multiply */
    REG.norm_eps = NORM_EPS;
    for (int t = 0; t < n_tok; t++) {
        load_local_w_norm(&WTB, &REG, t);
        load_local_i_x_A(&RAB, &REG, t);
        rmsnorm(&REG);
        store_o_nx(&RAB, &REG, t);
    }

    /* Ghi ket qua output cua code C ra out_C.txt */
    FILE *fo = fopen(out_file, "w");
    if (!fo) {
        perror(out_file);
        return 0;
    }
    for (int t = 0; t < n_tok; t++) {
        for (int j = 0; j < D_MODEL; j++) {
            fprintf(fo, "%04x\n", RAB.o_nx[t][j].bits);
        }
    }
    fclose(fo);

    /* So sanh voi golden */
    long exact = 0, mismatch = 0, nonfin = 0;
    double rmse_rms = 0.0;
    int pass = evaluate_golden(n_tok, &exact, &mismatch, &nonfin, &rmse_rms);
    double mismatch_pct = 100.0 * (double)mismatch / (double)all;

    printf("Output C      : %s\n", out_file);
    printf("So sanh %ld phan tu:\n", all);
    printf("Khop bit      : %ld (%.4f%%)\n", exact, 100.0 * (double)exact / (double)all);
    printf("Mismatch      : %ld (%.4f%%)\n", mismatch, mismatch_pct);
    printf("TEST %s %s mismatches=%ld samples=%ld\n",
           test_name, pass ? "PASS" : "FAIL", mismatch, all);

    if (out_mismatch) *out_mismatch = mismatch;
    if (out_samples)  *out_samples  = all;
    return pass;
}

int main(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "--tiling") == 0) {
        const char *dir = (argc >= 3) ? argv[2] : "golden_RMSnorm/layer_00";
        return run_tiling_dse(dir) ? 0 : 1;
    }

    if (argc >= 2 && strcmp(argv[1], "--all") == 0) {
        const char *root = (argc >= 3) ? argv[2] : "golden_RMSnorm";
        int found = 0;
        int all_pass = 1;
        long total_mismatch = 0;
        long total_samples = 0;

        for (int l = 0; l < 100; l++) {
            char dir[256], in_file[320], ref_file[320], w_file[320], out_file[320], tname[128];
            snprintf(dir, sizeof(dir), "%s/layer_%02d", root, l);
            snprintf(in_file, sizeof(in_file), "%s/attn.hc_pre.y.txt", dir);
            if (!file_exists(in_file)) continue;

            found++;
            snprintf(ref_file, sizeof(ref_file), "%s/attn.norm.out.txt", dir);
            snprintf(w_file, sizeof(w_file), "%s/w_norm.txt", dir);
            snprintf(out_file, sizeof(out_file), "%s/out_C.txt", dir);
            make_test_name(dir, tname, sizeof(tname));

            if (!file_exists(w_file)) {
                fprintf(stderr,
                        "\n[%s] Thieu file trong so: %s\n"
                        "Moi layer co w_norm rieng (layers.%d.attn_norm.weight).\n"
                        "Hay dung tools/golden_tools.py de trich w_norm.txt cho layer_%02d!\n",
                        dir, w_file, l, l);
                long expected = (long)N_TOKEN * D_MODEL;
                printf("TEST %s FAIL mismatches=%ld samples=%ld\n", tname, expected, expected);
                total_mismatch += expected;
                total_samples += expected;
                all_pass = 0;
                continue;
            }

            printf("\n=== %s ===\n", dir);
            long mm = 0, sm = 0;
            int ok = run_layer(in_file, w_file, ref_file, out_file, tname, &mm, &sm);
            total_mismatch += mm;
            total_samples += sm;
            if (!ok) all_pass = 0;
        }

        if (found == 0) {
            fprintf(stderr, "Khong tim thay layer_XX trong thu muc: %s\n", root);
            return 1;
        }

        printf("\nTEST rmsnorm_all %s mismatches=%ld samples=%ld\n",
               all_pass ? "PASS" : "FAIL", total_mismatch, total_samples);
        return all_pass ? 0 : 1;
    }

    const char *dir = (argc >= 2) ? argv[1] : "golden_RMSnorm/layer_00";
    char in_file[320], ref_file[320], w_file[320], out_file[320], tname[128];

    snprintf(in_file, sizeof(in_file), "%s/attn.hc_pre.y.txt", dir);
    snprintf(ref_file, sizeof(ref_file), "%s/attn.norm.out.txt", dir);
    make_test_name(dir, tname, sizeof(tname));

    if (argc >= 3) {
        snprintf(w_file, sizeof(w_file), "%s", argv[2]);
    } else {
        snprintf(w_file, sizeof(w_file), "%s/w_norm.txt", dir);
        if (!file_exists(w_file) && strcmp(dir, "golden_RMSnorm/layer_00") == 0 &&
            file_exists("data/w_norm.txt")) {
            snprintf(w_file, sizeof(w_file), "data/w_norm.txt");
        }
    }

    if (argc >= 4) {
        snprintf(out_file, sizeof(out_file), "%s", argv[3]);
    } else {
        snprintf(out_file, sizeof(out_file), "%s/out_C.txt", dir);
    }

    if (!file_exists(w_file)) {
        fprintf(stderr,
                "Thieu file trong so: %s\n"
                "Moi layer co w_norm (input_layernorm.weight) rieng, khong dung chung w_norm cua layer_00.\n"
                "Cach dung: %s <thu_muc_layer> [w_norm.txt] [out_C.txt]\n"
                "Hoac chay tat ca: %s --all [golden_RMSnorm]\n",
                w_file, argv[0], argv[0]);
        return 1;
    }

    int pass = run_layer(in_file, w_file, ref_file, out_file, tname, NULL, NULL);
    return pass ? 0 : 1;
}
