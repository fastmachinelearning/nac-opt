#ifndef DEFINES_H_
#define DEFINES_H_

#include "ap_fixed.h"
#include "ap_int.h"
#include "nnet_utils/nnet_types.h"
#include <cstddef>
#include <cstdio>

// hls-fpga-machine-learning insert numbers
#define N_INPUT_1_1 26
#define N_LAYER_2 64
#define N_LAYER_2 64
#define N_LAYER_5 32
#define N_LAYER_5 32
#define N_LAYER_8 16
#define N_LAYER_8 16
#define N_LAYER_11 32
#define N_LAYER_11 32
#define N_LAYER_14 1


// hls-fpga-machine-learning insert layer-precision
typedef ap_fixed<8,3> input_t;
typedef ap_fixed<8,3> dense_1_accum_t;
typedef ap_fixed<8,3> layer2_t;
typedef ap_fixed<8,3> dense_1_weight_t;
typedef ap_fixed<8,3> dense_1_bias_t;
typedef ap_uint<1> layer2_index;
typedef ap_fixed<8,3> layer4_t;
typedef ap_fixed<18,8> act_1_table_t;
typedef ap_fixed<8,3> dense_2_accum_t;
typedef ap_fixed<8,3> layer5_t;
typedef ap_fixed<8,3> dense_2_weight_t;
typedef ap_fixed<8,3> dense_2_bias_t;
typedef ap_uint<1> layer5_index;
typedef ap_fixed<8,3> layer7_t;
typedef ap_fixed<18,8> act_2_table_t;
typedef ap_fixed<8,3> dense_3_accum_t;
typedef ap_fixed<8,3> layer8_t;
typedef ap_fixed<8,3> dense_3_weight_t;
typedef ap_fixed<8,3> dense_3_bias_t;
typedef ap_uint<1> layer8_index;
typedef ap_fixed<8,3> layer10_t;
typedef ap_fixed<18,8> act_3_table_t;
typedef ap_fixed<8,3> dense_4_accum_t;
typedef ap_fixed<8,3> layer11_t;
typedef ap_fixed<8,3> dense_4_weight_t;
typedef ap_fixed<8,3> dense_4_bias_t;
typedef ap_uint<1> layer11_index;
typedef ap_fixed<8,3> layer13_t;
typedef ap_fixed<18,8> act_4_table_t;
typedef ap_fixed<8,3> y_out_accum_t;
typedef ap_fixed<8,3> result_t;
typedef ap_fixed<8,3> y_out_weight_t;
typedef ap_fixed<8,3> y_out_bias_t;
typedef ap_uint<1> layer14_index;


#endif
