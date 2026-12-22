#include "tiling.h"
#include "data_type.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void dma_read_bf16(bf16 *dst, const bf16 *src, size_t count, PerfStats *st)
{
    memcpy(dst, src, count * sizeof(bf16));
    st->read_calls += 1;
    st->bytes_read += (long long)(count * sizeof(bf16));
}

static void dma_write_bf16(bf16 *dst, const bf16 *src, size_t count, PerfStats *st)
{
    memcpy(dst, src, count * sizeof(bf16));
    st->write_calls += 1;
    st->bytes_write += (long long)(count * sizeof(bf16));
}

/* Kernel 1: Xu ly tron 1 block cur_ts token (khi Td == D_MODEL) */
static void kernel_rmsnorm_block(
    const bf16 *in_buf,
    const bf16 *w_buf,
    bf16 *out_buf,
    int cur_ts,
    float norm_eps,
    PerfStats *st
)
{
    static float row_fp32[D_MODEL];
    st->compute_calls += 1;

    for (int i = 0; i < cur_ts; i++) {
        const bf16 *x_row = in_buf + (size_t)i * D_MODEL;
        bf16 *y_row = out_buf + (size_t)i * D_MODEL;

        float sum_x2 = 0.0f;
        for (int j = 0; j < D_MODEL; j++) {
            float x = bf16_to_fp32(x_row[j]);
            row_fp32[j] = x;
            sum_x2 += x * x;
        }
        float inv_rms = 1.0f / sqrtf(sum_x2 / (float)D_MODEL + norm_eps);

        for (int j = 0; j < D_MODEL; j++) {
            float w = bf16_to_fp32(w_buf[j]);
            y_row[j] = fp32_to_bf16((row_fp32[j] * inv_rms) * w);
        }

        st->fp32_ops += 4LL * D_MODEL + 4LL;
        st->cast_ops += 3LL * D_MODEL;
    }
}

/* Kernel 2a: Tich luy sum(x^2) tren 1 tile kich thuoc Td */
static float kernel_accum_sq_tile(const bf16 *in_tile, int td, PerfStats *st)
{
    st->compute_calls += 1;
    float sum = 0.0f;
    for (int j = 0; j < td; j++) {
        float x = bf16_to_fp32(in_tile[j]);
        sum += x * x;
    }
    st->fp32_ops += 2LL * td;
    st->cast_ops += (long long)td;
    return sum;
}

/* Kernel 2b: Tinh inv_rms = 1 / sqrt(sum / D + eps) */
static float kernel_calc_inv_rms(float sum_x2, int d_model, float norm_eps, PerfStats *st)
{
    st->compute_calls += 1;
    st->fp32_ops += 4LL;
    return 1.0f / sqrtf(sum_x2 / (float)d_model + norm_eps);
}

/* Kernel 2c: Chuan hoa & nhan w_norm tren 1 tile kich thuoc Td */
static void kernel_norm_mul_tile(
    const bf16 *in_tile,
    const bf16 *w_tile,
    bf16 *out_tile,
    int td,
    float inv_rms,
    PerfStats *st
)
{
    st->compute_calls += 1;
    for (int j = 0; j < td; j++) {
        float x = bf16_to_fp32(in_tile[j]);
        float w = bf16_to_fp32(w_tile[j]);
        out_tile[j] = fp32_to_bf16((x * inv_rms) * w);
    }
    st->fp32_ops += 2LL * td;
    st->cast_ops += 3LL * td;
}

void run_rmsnorm_tiled(
    RAB_format *RAB,
    WTB_format *WTB,
    int n_tok,
    float norm_eps,
    const TileConfig *cfg,
    PerfStats *stats
)
{
    memset(stats, 0, sizeof(*stats));

    int ts = (cfg->Ts > 0 && cfg->Ts <= n_tok) ? cfg->Ts : n_tok;
    int td = (cfg->Td > 0 && cfg->Td <= D_MODEL) ? cfg->Td : D_MODEL;

    /* Truong hop 1: Token-level tiling (Td == D_MODEL) */
    if (td == D_MODEL) {
        size_t blk_elems = (size_t)ts * D_MODEL;
        bf16 *in_buf  = (bf16 *)malloc(blk_elems * sizeof(bf16));
        bf16 *out_buf = (bf16 *)malloc(blk_elems * sizeof(bf16));
        bf16 *w_buf   = (bf16 *)malloc((size_t)D_MODEL * sizeof(bf16));

        /* SRAM on-chip: in_buf (BF16) + w_buf (BF16) + out_buf (BF16) */
        stats->sram_bytes = (2 * blk_elems + (size_t)D_MODEL) * sizeof(bf16);

        if (cfg->reuse_w) {
            dma_read_bf16(w_buf, WTB->w_norm[0], D_MODEL, stats);
        }

        for (int t0 = 0; t0 < n_tok; t0 += ts) {
            int cur_ts = (t0 + ts <= n_tok) ? ts : (n_tok - t0);
            if (!cfg->reuse_w) {
                dma_read_bf16(w_buf, WTB->w_norm[t0], D_MODEL, stats);
            }
            dma_read_bf16(in_buf, &RAB->i_x_A[t0][0], (size_t)cur_ts * D_MODEL, stats);
            kernel_rmsnorm_block(in_buf, w_buf, out_buf, cur_ts, norm_eps, stats);
            dma_write_bf16(&RAB->o_nx[t0][0], out_buf, (size_t)cur_ts * D_MODEL, stats);
        }

        free(in_buf);
        free(out_buf);
        free(w_buf);
        return;
    }

    /* Truong hop 2: 2D Tiling (Td < D_MODEL) */
    bf16 *w_full   = (bf16 *)malloc((size_t)D_MODEL * sizeof(bf16));
    bf16 *w_tile   = (bf16 *)malloc((size_t)td * sizeof(bf16));
    bf16 *in_tile  = (bf16 *)malloc((size_t)td * sizeof(bf16));
    bf16 *out_tile = (bf16 *)malloc((size_t)td * sizeof(bf16));
    bf16 *line_buf = (bf16 *)malloc((size_t)D_MODEL * sizeof(bf16));

    if (cfg->two_pass == 0) {
        /* 1-Pass + Line Buffer (giu 1 token BF16 = 8 KB on-chip) */
        stats->sram_bytes = ((size_t)D_MODEL
                           + (cfg->reuse_w ? (size_t)D_MODEL : (size_t)td)
                           + (size_t)td) * sizeof(bf16);
    } else {
        /* 2-Pass Zero Line Buffer (chi giu 1 tile in/out + w) */
        stats->sram_bytes = ((size_t)td
                           + (cfg->reuse_w ? (size_t)D_MODEL : (size_t)td)
                           + (size_t)td) * sizeof(bf16);
    }

    if (cfg->reuse_w) {
        for (int d0 = 0; d0 < D_MODEL; d0 += td) {
            int cur_td = (d0 + td <= D_MODEL) ? td : (D_MODEL - d0);
            dma_read_bf16(&w_full[d0], &WTB->w_norm[0][d0], (size_t)cur_td, stats);
        }
    }

    for (int t = 0; t < n_tok; t++) {
        float sum_x2 = 0.0f;

        /* Pass 1: Doc stream theo tile Td va tich luy sum(x^2) */
        for (int d0 = 0; d0 < D_MODEL; d0 += td) {
            int cur_td = (d0 + td <= D_MODEL) ? td : (D_MODEL - d0);
            bf16 *dst = (cfg->two_pass == 0) ? &line_buf[d0] : in_tile;
            dma_read_bf16(dst, &RAB->i_x_A[t][d0], (size_t)cur_td, stats);
            sum_x2 += kernel_accum_sq_tile(dst, cur_td, stats);
        }

        float inv_rms = kernel_calc_inv_rms(sum_x2, D_MODEL, norm_eps, stats);

        /* Pass 2: Chuan hoa va nhan w_norm theo tung tile Td */
        for (int d0 = 0; d0 < D_MODEL; d0 += td) {
            int cur_td = (d0 + td <= D_MODEL) ? td : (D_MODEL - d0);
            const bf16 *x_ptr;
            if (cfg->two_pass == 0) {
                x_ptr = &line_buf[d0]; /* Doc tu Line Buffer on-chip */
            } else {
                dma_read_bf16(in_tile, &RAB->i_x_A[t][d0], (size_t)cur_td, stats);
                x_ptr = in_tile;
            }

            const bf16 *w_ptr;
            if (cfg->reuse_w) {
                w_ptr = &w_full[d0];
            } else {
                dma_read_bf16(w_tile, &WTB->w_norm[t][d0], (size_t)cur_td, stats);
                w_ptr = w_tile;
            }

            kernel_norm_mul_tile(x_ptr, w_ptr, out_tile, cur_td, inv_rms, stats);
            dma_write_bf16(&RAB->o_nx[t][d0], out_tile, (size_t)cur_td, stats);
        }
    }

    free(w_full);
    free(w_tile);
    free(in_tile);
    free(out_tile);
    free(line_buf);
}
