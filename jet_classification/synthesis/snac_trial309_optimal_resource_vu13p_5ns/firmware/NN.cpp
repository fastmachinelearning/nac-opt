#include <iostream>

#include "NN.h"
#include "parameters.h"


void NN(
    input_t x_in[N_INPUT_1_1],
    result_t layer14_out[N_LAYER_14]
) {

    // hls-fpga-machine-learning insert IO
    #pragma HLS ARRAY_RESHAPE variable=x_in complete dim=0
    #pragma HLS ARRAY_PARTITION variable=layer14_out complete dim=0
    #pragma HLS INTERFACE ap_vld port=x_in,layer14_out 
    #pragma HLS PIPELINE 

    // hls-fpga-machine-learning insert load weights
#ifndef __SYNTHESIS__
    static bool loaded_weights = false;
    if (!loaded_weights) {
        nnet::load_weights_from_txt<dense_1_weight_t, 1664>(w2, "w2.txt");
        nnet::load_weights_from_txt<dense_1_bias_t, 64>(b2, "b2.txt");
        nnet::load_weights_from_txt<dense_2_weight_t, 2048>(w5, "w5.txt");
        nnet::load_weights_from_txt<dense_2_bias_t, 32>(b5, "b5.txt");
        nnet::load_weights_from_txt<dense_3_weight_t, 512>(w8, "w8.txt");
        nnet::load_weights_from_txt<dense_3_bias_t, 16>(b8, "b8.txt");
        nnet::load_weights_from_txt<dense_4_weight_t, 512>(w11, "w11.txt");
        nnet::load_weights_from_txt<dense_4_bias_t, 32>(b11, "b11.txt");
        nnet::load_weights_from_txt<y_out_weight_t, 32>(w14, "w14.txt");
        nnet::load_weights_from_txt<y_out_bias_t, 1>(b14, "b14.txt");
        loaded_weights = true;    }
#endif
    // ****************************************
    // NETWORK INSTANTIATION
    // ****************************************

    // hls-fpga-machine-learning insert layers

    layer2_t layer2_out[N_LAYER_2];
    #pragma HLS ARRAY_PARTITION variable=layer2_out complete dim=0
    nnet::dense<input_t, layer2_t, config2>(x_in, layer2_out, w2, b2); // dense_1

    layer4_t layer4_out[N_LAYER_2];
    #pragma HLS ARRAY_PARTITION variable=layer4_out complete dim=0
    nnet::relu<layer2_t, layer4_t, relu_config4>(layer2_out, layer4_out); // act_1

    layer5_t layer5_out[N_LAYER_5];
    #pragma HLS ARRAY_PARTITION variable=layer5_out complete dim=0
    nnet::dense<layer4_t, layer5_t, config5>(layer4_out, layer5_out, w5, b5); // dense_2

    layer7_t layer7_out[N_LAYER_5];
    #pragma HLS ARRAY_PARTITION variable=layer7_out complete dim=0
    nnet::relu<layer5_t, layer7_t, relu_config7>(layer5_out, layer7_out); // act_2

    layer8_t layer8_out[N_LAYER_8];
    #pragma HLS ARRAY_PARTITION variable=layer8_out complete dim=0
    nnet::dense<layer7_t, layer8_t, config8>(layer7_out, layer8_out, w8, b8); // dense_3

    layer10_t layer10_out[N_LAYER_8];
    #pragma HLS ARRAY_PARTITION variable=layer10_out complete dim=0
    nnet::relu<layer8_t, layer10_t, relu_config10>(layer8_out, layer10_out); // act_3

    layer11_t layer11_out[N_LAYER_11];
    #pragma HLS ARRAY_PARTITION variable=layer11_out complete dim=0
    nnet::dense<layer10_t, layer11_t, config11>(layer10_out, layer11_out, w11, b11); // dense_4

    layer13_t layer13_out[N_LAYER_11];
    #pragma HLS ARRAY_PARTITION variable=layer13_out complete dim=0
    nnet::sigmoid<layer11_t, layer13_t, sigmoid_config13>(layer11_out, layer13_out); // act_4

    nnet::dense<layer13_t, result_t, config14>(layer13_out, layer14_out, w14, b14); // y_out

}

