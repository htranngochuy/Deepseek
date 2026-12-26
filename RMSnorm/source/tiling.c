#include "tiling.h"
#include "data_type.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void dma_read_bf16(bf16 *dst, const bf16 *src, size_t count, Unit *st)
{
    memcpy(dst, src, count * sizeof(bf16));
    st->read_calls += 1;
    st->bytes_read += (long long)(count * sizeof(bf16));
}

static void dma_write_bf16(bf16 *dst, const bf16 *src, size_t count, Unit *st)
{
    memcpy(dst, src, count * sizeof(bf16));
    st->write_calls += 1;
    st->bytes_write += (long long)(count * sizeof(bf16));
}

// Khi Td = D_MODEL 
static void kernel_rmsnorm_block(
    const bf16 *line_buf,
    const bf16 *w_buf,
    bf16 *out_buf,
    int cur_ts,
    float norm_eps,
    Unit *st
)
{
    static float row_fp32[D_MODEL];
    st->compute_calls += 1;

    for (int i = 0; i < cur_ts; i++) {
        const bf16 *x_row = line_buf + (size_t)i * D_MODEL;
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


static float kernel_accum_sq_tile(const bf16 *x_tile, int td, Unit *st)
{
    st->compute_calls += 1;
    float sum = 0.0f;
    for (int j = 0; j < td; j++) {
        float x = bf16_to_fp32(x_tile[j]);
        sum += x * x;
    }
    st->fp32_ops += 2LL * td;
    st->cast_ops += (long long)td;
    return sum;
}


static float kernel_calc_inv_rms(float sum_x2, int d_model, float norm_eps, Unit *st)
{
    st->compute_calls += 1;
    st->fp32_ops += 4LL;
    return 1.0f / sqrtf(sum_x2 / (float)d_model + norm_eps);
}


static void kernel_norm_mul_tile(
    const bf16 *x_tile,
    const bf16 *w_tile,
    bf16 *y_tile,
    int td,
    float inv_rms,
    Unit *st
)
{
    st->compute_calls += 1;
    for (int j = 0; j < td; j++) {
        float x = bf16_to_fp32(x_tile[j]);
        float w = bf16_to_fp32(w_tile[j]);
        y_tile[j] = fp32_to_bf16((x * inv_rms) * w);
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
    Unit *stats
)
{
    memset(stats, 0, sizeof(*stats));

    int ts = (cfg->Ts > 0 && cfg->Ts <= n_tok) ? cfg->Ts : n_tok;
    int td = (cfg->Td > 0 && cfg->Td <= D_MODEL) ? cfg->Td : D_MODEL;

    size_t blk_elems = (size_t)ts * D_MODEL;
    bf16 *line_buf = (bf16 *)malloc(blk_elems * sizeof(bf16));
    bf16 *out_buf  = (bf16 *)malloc(blk_elems * sizeof(bf16));
    bf16 *w_buf    = (bf16 *)malloc((size_t)D_MODEL * sizeof(bf16));

    /* SRAM on-chip: line_buf (Ts x 8 KB) + w_buf (8 KB) + out_buf (Ts x 8 KB) */
    stats->sram_bytes = (2 * blk_elems + (size_t)D_MODEL) * sizeof(bf16);

    if (cfg->reuse_w) {
        dma_read_bf16(w_buf, WTB->w_norm[0], D_MODEL, stats);
    }

    for (int t0 = 0; t0 < n_tok; t0 += ts) {
        int cur_ts = (t0 + ts <= n_tok) ? ts : (n_tok - t0);

        if (!cfg->reuse_w) {
            dma_read_bf16(w_buf, WTB->w_norm[t0], D_MODEL, stats);
        }

        /* Doc cur_ts token tu RAB vao Line Buffer on-chip */
        dma_read_bf16(line_buf, &RAB->i_x_A[t0][0], (size_t)cur_ts * D_MODEL, stats);

        if (td == D_MODEL) {
            kernel_rmsnorm_block(line_buf, w_buf, out_buf, cur_ts, norm_eps, stats);
        } else {
            for (int i = 0; i < cur_ts; i++) {
                const bf16 *x_row = line_buf + (size_t)i * D_MODEL;
                bf16 *y_row = out_buf + (size_t)i * D_MODEL;

                /*  tich luy sum(x^2) theo tung tile Td */
                float sum_x2 = 0.0f;
                for (int d0 = 0; d0 < D_MODEL; d0 += td) {
                    int cur_td = (d0 + td <= D_MODEL) ? td : (D_MODEL - d0);
                    sum_x2 += kernel_accum_sq_tile(x_row + d0, cur_td, stats);
                }

                float inv_rms = kernel_calc_inv_rms(sum_x2, D_MODEL, norm_eps, stats);

                /* chuan hoa & nhan w_norm theo tung tile Td */
                for (int d0 = 0; d0 < D_MODEL; d0 += td) {
                    int cur_td = (d0 + td <= D_MODEL) ? td : (D_MODEL - d0);
                    kernel_norm_mul_tile(x_row + d0, w_buf + d0, y_row + d0, cur_td, inv_rms, stats);
                }
            }
        }

        /* ghi cur_ts token ket qua ra RAB->o_nx */
        dma_write_bf16(&RAB->o_nx[t0][0], out_buf, (size_t)cur_ts * D_MODEL, stats);
    }

    free(line_buf);
    free(out_buf);
    free(w_buf);
}
