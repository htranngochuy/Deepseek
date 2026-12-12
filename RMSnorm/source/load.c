#include "load.h"
#include <string.h>

void load_local_i_x_A(
    RAB_format *RAB, 
    registers_format *registers,
    int token_id
) {
    memcpy(
        registers->local_i_x_A[0],
        RAB->i_x_A[token_id], 
        sizeof(RAB->i_x_A[token_id]));
}

void load_local_w_norm(
    WTB_format *WTB, 
    registers_format *registers,
    int token_id 
) {
    memcpy(
        registers->local_w_norm[0],
        WTB->w_norm[token_id], 
        sizeof(WTB->w_norm[token_id]));
}