#ifndef NN_H_
#define NN_H_

#include "ap_fixed.h"
#include "ap_int.h"
#include "hls_stream.h"

#include "defines.h"


// Prototype of top level function for C-synthesis
void NN(
    input_t x_in[N_INPUT_1_1],
    result_t layer14_out[N_LAYER_14]
);


#endif
