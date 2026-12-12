#include "data_type.h"

float bf16_to_fp32(bf16 b) {
    uint32_t sign = ((uint32_t)(b.bits & 0x8000)) << 16;
    uint32_t exponent = ((uint32_t)(b.bits & 0x7F80)) << 16;
    uint32_t mantissa = ((uint32_t)(b.bits & 0x007F)) << 16;
    uint32_t fp32_bits = sign | exponent | mantissa;
    float result;
    memcpy(&result, &fp32_bits, sizeof(result));
    return result;
}
 

   bf16 fp32_to_bf16(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    bf16 b;
    if (((u & 0x7F800000u) >> 23) == 255u) {
        b.bits = (uint16_t)((u >> 16) | !!(u & 0x007FFFFFu));
    } else {
        u += 0x7FFFu + ((u >> 16) & 1u);
        b.bits = (uint16_t)(u >> 16);
    }
    return b;
}

