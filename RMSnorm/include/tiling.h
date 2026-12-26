#ifndef TILING_H
#define TILING_H

#include <stddef.h>
#include "data_struct.h"


typedef struct {
    const char *name;
    int Ts;       /* Chieu Token */
    int Td;       /* Chieu D_model */
    int reuse_w;  /* 1: doc w_norm 1 lan giu on-chip (8 KB); 0: doc lai moi block Ts */
} TileConfig;

typedef struct {
    long long fp32_ops;      /* So phep toan */
    long long cast_ops;      /* So phep chuyen kieu BF16 <-> FP32 */
    long long compute_calls; /* So lan goi ham tinh toan  */
    long long read_calls;    /* So lan goi ham doc du lieu (DRAM -> Buffer) */
    long long write_calls;   /* So lan goi ham ghi du lieu (Buffer -> DRAM) */
    long long bytes_read;    /* So byte doc tu DRAM */
    long long bytes_write;   /* So byte ghi ra DRAM */
    size_t    sram_bytes;    /* Kich thuoc SRAM/Buffer on-chip can thiet (byte) */
} Unit;

void run_rmsnorm_tiled(
    RAB_format *RAB,
    WTB_format *WTB,
    int n_tok,
    float norm_eps,
    const TileConfig *cfg,
    Unit *stats
);

#endif
