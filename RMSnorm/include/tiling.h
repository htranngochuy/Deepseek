#ifndef TILING_H
#define TILING_H

#include <stddef.h>
#include "data_struct.h"

typedef struct {
    const char *name;
    int Ts;        /* So token moi tile (vd: 1, 16, 1024) */
    int Td;        /* So phan tu chieu D moi tile (vd: 64, 256, 4096) */
    int two_pass;  /* 0: 1-pass + line buffer; 1: 2-pass doc lai i_x_A tu DRAM */
    int reuse_w;   /* 1: doc w_norm 1 lan giu on-chip; 0: doc lai moi tile/token */
} TileConfig;

typedef struct {
    long long fp32_ops;      /* Tong so phep toan FP32 (MUL, ADD, DIV/SQRT/RECIP) */
    long long cast_ops;      /* Tong so phep chuyen kieu BF16 <-> FP32 */
    long long compute_calls; /* Tong so lan goi ham tinh toan (kernel) */
    long long read_calls;    /* Tong so lan goi ham doc du lieu (DRAM -> Buffer) */
    long long write_calls;   /* Tong so lan goi ham ghi du lieu (Buffer -> DRAM) */
    long long bytes_read;    /* Tong so byte doc tu DRAM */
    long long bytes_write;   /* Tong so byte ghi ra DRAM */
    size_t    sram_bytes;    /* Kich thuoc buffer/SRAM on-chip uoc tinh (byte) */
} PerfStats;

void run_rmsnorm_tiled(
    RAB_format *RAB,
    WTB_format *WTB,
    int n_tok,
    float norm_eps,
    const TileConfig *cfg,
    PerfStats *stats
);

#endif
