#include "kernel.h"


void rmsnorm(
    registers_format *reg
) {
    float sum_i_x = 0.0f;
    for (int j = 0; j < D_MODEL; j++) {
        float i_A_fp32 = bf16_to_fp32(reg->local_i_x_A[0][j]);
        reg->i_x_A[0][j] = i_A_fp32;
        sum_i_x += i_A_fp32 * i_A_fp32;
    }
    reg->sum_xi_squared = sum_i_x;

    float rms = sqrtf(sum_i_x / (float)D_MODEL + reg->norm_eps);
    for (int j = 0; j < D_MODEL; j++) {
        reg->i_x_A_nga[0][j] = reg->i_x_A[0][j] / rms;
    }

    for (int j = 0; j < D_MODEL; j++) {
        float w_norm_fp32 = bf16_to_fp32(reg->local_w_norm[0][j]);
        reg->o_nx[0][j] = fp32_to_bf16(reg->i_x_A_nga[0][j] * w_norm_fp32);
    }
}