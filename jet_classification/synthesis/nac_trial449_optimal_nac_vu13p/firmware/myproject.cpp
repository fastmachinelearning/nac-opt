#include <iostream>

#include "myproject.h"
#include "parameters.h"


void myproject(
    input_t x_in[N_INPUT_1_1*N_INPUT_2_1],
    result_t layer15_out[N_LAYER_15]
) {

    // hls-fpga-machine-learning insert IO
    #pragma HLS ARRAY_RESHAPE variable=x_in complete dim=0
    #pragma HLS ARRAY_PARTITION variable=layer15_out complete dim=0
    #pragma HLS INTERFACE ap_vld port=x_in,layer15_out 
    #pragma HLS PIPELINE

    // hls-fpga-machine-learning insert load weights
#ifndef __SYNTHESIS__
    static bool loaded_weights = false;
    if (!loaded_weights) {
        nnet::load_weights_from_txt<dense_1_weight_t, 2880>(w3, "w3.txt");
        nnet::load_weights_from_txt<dense_1_bias_t, 120>(b3, "b3.txt");
        nnet::load_weights_from_txt<dense_2_weight_t, 3840>(w6, "w6.txt");
        nnet::load_weights_from_txt<dense_2_bias_t, 32>(b6, "b6.txt");
        nnet::load_weights_from_txt<dense_3_weight_t, 512>(w9, "w9.txt");
        nnet::load_weights_from_txt<dense_3_bias_t, 16>(b9, "b9.txt");
        nnet::load_weights_from_txt<dense_4_weight_t, 512>(w12, "w12.txt");
        nnet::load_weights_from_txt<dense_4_bias_t, 32>(b12, "b12.txt");
        nnet::load_weights_from_txt<y_out_weight_t, 160>(w15, "w15.txt");
        nnet::load_weights_from_txt<y_out_bias_t, 5>(b15, "b15.txt");
        loaded_weights = true;    }
#endif
    // ****************************************
    // NETWORK INSTANTIATION
    // ****************************************

    // hls-fpga-machine-learning insert layers

    auto& layer2_out = x_in;
    layer3_t layer3_out[N_LAYER_3];
    #pragma HLS ARRAY_PARTITION variable=layer3_out complete dim=0
    nnet::dense<input_t, layer3_t, config3>(layer2_out, layer3_out, w3, b3); // dense_1

    layer5_t layer5_out[N_LAYER_3];
    #pragma HLS ARRAY_PARTITION variable=layer5_out complete dim=0
    nnet::relu<layer3_t, layer5_t, relu_config5>(layer3_out, layer5_out); // act_1

    layer6_t layer6_out[N_LAYER_6];
    #pragma HLS ARRAY_PARTITION variable=layer6_out complete dim=0
    nnet::dense<layer5_t, layer6_t, config6>(layer5_out, layer6_out, w6, b6); // dense_2

    layer8_t layer8_out[N_LAYER_6];
    #pragma HLS ARRAY_PARTITION variable=layer8_out complete dim=0
    nnet::relu<layer6_t, layer8_t, relu_config8>(layer6_out, layer8_out); // act_2

    layer9_t layer9_out[N_LAYER_9];
    #pragma HLS ARRAY_PARTITION variable=layer9_out complete dim=0
    nnet::dense<layer8_t, layer9_t, config9>(layer8_out, layer9_out, w9, b9); // dense_3

    layer11_t layer11_out[N_LAYER_9];
    #pragma HLS ARRAY_PARTITION variable=layer11_out complete dim=0
    nnet::relu<layer9_t, layer11_t, relu_config11>(layer9_out, layer11_out); // act_3

    layer12_t layer12_out[N_LAYER_12];
    #pragma HLS ARRAY_PARTITION variable=layer12_out complete dim=0
    nnet::dense<layer11_t, layer12_t, config12>(layer11_out, layer12_out, w12, b12); // dense_4

    layer14_t layer14_out[N_LAYER_12];
    #pragma HLS ARRAY_PARTITION variable=layer14_out complete dim=0
    nnet::sigmoid<layer12_t, layer14_t, sigmoid_config14>(layer12_out, layer14_out); // act_4

    nnet::dense<layer14_t, result_t, config15>(layer14_out, layer15_out, w15, b15); // y_out

}

