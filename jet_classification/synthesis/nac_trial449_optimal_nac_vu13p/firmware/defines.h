#ifndef DEFINES_H_
#define DEFINES_H_

#include "ap_fixed.h"
#include "ap_int.h"
#include "nnet_utils/nnet_types.h"
#include <cstddef>
#include <cstdio>

// hls-fpga-machine-learning insert numbers
#define N_INPUT_1_1 8
#define N_INPUT_2_1 3
#define N_SIZE_0_2 24
#define N_LAYER_3 120
#define N_LAYER_3 120
#define N_LAYER_6 32
#define N_LAYER_6 32
#define N_LAYER_9 16
#define N_LAYER_9 16
#define N_LAYER_12 32
#define N_LAYER_12 32
#define N_LAYER_15 5


// hls-fpga-machine-learning insert layer-precision
typedef ap_fixed<8,3> input_t;
typedef ap_fixed<8,3> dense_1_accum_t;
typedef ap_fixed<8,3> layer3_t;
typedef ap_fixed<8,3> dense_1_weight_t;
typedef ap_fixed<8,3> dense_1_bias_t;
typedef ap_uint<1> layer3_index;
typedef ap_fixed<8,3> layer5_t;
typedef ap_fixed<18,8> act_1_table_t;
typedef ap_fixed<8,3> dense_2_accum_t;
typedef ap_fixed<8,3> layer6_t;
typedef ap_fixed<8,3> dense_2_weight_t;
typedef ap_fixed<8,3> dense_2_bias_t;
typedef ap_uint<1> layer6_index;
typedef ap_fixed<8,3> layer8_t;
typedef ap_fixed<18,8> act_2_table_t;
typedef ap_fixed<8,3> dense_3_accum_t;
typedef ap_fixed<8,3> layer9_t;
typedef ap_fixed<8,3> dense_3_weight_t;
typedef ap_fixed<8,3> dense_3_bias_t;
typedef ap_uint<1> layer9_index;
typedef ap_fixed<8,3> layer11_t;
typedef ap_fixed<18,8> act_3_table_t;
typedef ap_fixed<8,3> dense_4_accum_t;
typedef ap_fixed<8,3> layer12_t;
typedef ap_fixed<8,3> dense_4_weight_t;
typedef ap_fixed<8,3> dense_4_bias_t;
typedef ap_uint<1> layer12_index;
typedef ap_fixed<8,3> layer14_t;
typedef ap_fixed<18,8> act_4_table_t;
typedef ap_fixed<8,3> y_out_accum_t;
typedef ap_fixed<8,3> result_t;
typedef ap_fixed<8,3> y_out_weight_t;
typedef ap_fixed<8,3> y_out_bias_t;
typedef ap_uint<1> layer15_index;


#endif
