#include <stdio.h>
#include <math.h>
#include <stdlib.h>

const int IS_OUTPUT_NODE = 1;
const int IS_HIDDEN_NODE = 0;
const int IS_OUTPUT_LAYER = 1;
const int IS_HIDDEN_LAYER = 0;

int number_of_procs;
int proc_id;

typedef struct {
    float * weights;
    int weights_len;
    float * inputs;
    int inputs_len;
    float output;
    float post_activation_output;
    int is_output_node; // 1 if output node, 0 if hidden node
    float * error_term;
    int err_term_len;
    float (*func)(float);
} hidden_layer_node;

typedef struct  {
    hidden_layer_node * layer_weights;
    int no_of_nodes;
    float * outputs;
    int is_output_layer; // 1 if output layer, 0 if hidden layer
} hidden_layer;


float tanh_calc(float value) {
    return tanh(value);
}

float relu_calc(float value) {
    if(value > 0) {
        return value;
    }
    else {
        return 0;
    }
}

float linear_calc(float value) {
    return value;
}

float tanh_derivative(float value) {
    return 1 - (tanh_calc(value) * tanh_calc(value));
}

float relu_derivative(float value) {
    if(value > 0) {
        return 1;
    }
    else {
        return 0;
    }
}

float linear_derivative(float value) {
    return 1;
}

float squared_error_SISO(float output, float target) {
    float error = output - target;
    return (error * error) / 2;
}

float squared_error_MISO(float * outputs, int outputs_len, float * targets, int targets_len) {
    float sum = 0;
    for(int i = 0; i < outputs_len; i++) {
        float error = outputs[i] - targets[i];
        sum += (error * error);
    }
    return sum / outputs_len;
}

float MSE_derivative(float output, float target) {
    return output - target;
}

float forward_pass_single_node( float * curr_weights, int curr_weights_len, float * inputs, int inputs_len, float (*func)(float) ) {

    //for(auto k : curr_weights) {
    //    printf("Size of Node: %f", k);
    //}
    //printf("\n");

    if(inputs_len != curr_weights_len) { // input no. must equal number of weights in the node
        //std::cout << "Input: " << inputs.size() << " Weights " << curr_weights.size() << std::endl;
        return 0;
    }

    float output = 1.0;
    for(int i = 0; i < curr_weights_len; i++) { // for all the weights in the node
        //std::cout << "Input: " << inputs.at(i) << " Weight: " << curr_weights.at(i) << " Makes " << inputs.at(i) * curr_weights.at(i) << std::endl;
        output += inputs[i] * curr_weights[i]; // multiply the input with that input's corresponding weight
        // and sum these products together
    }

    //output = func(output);
    return output; // one singular output
}

hidden_layer forward_pass_layer(hidden_layer * hl, float * inputs, int inputs_len) {
    
    float * outputs = (float*)malloc(hl->no_of_nodes * sizeof(float));
    
    for(int i = 0; i < hl->no_of_nodes; i++) { // for all nodes
        //printf("Size of Layers: %d \n", hl.layer_weights.at(i).weights.size());
        float (*func)(float) = hl->layer_weights[i].func; // get the activation function for this node
        hl->layer_weights[i].output = forward_pass_single_node(hl->layer_weights[i].weights, hl->layer_weights[i].weights_len, inputs, inputs_len, func);
        hl->layer_weights[i].post_activation_output = hl->layer_weights[i].func(hl->layer_weights[i].output);
        hl->layer_weights[i].inputs = inputs; // store the inputs for backpropagation
        outputs[i] = (hl->layer_weights[i].post_activation_output); // get the node output thing
        //std::cout << outputs.back() << std::endl;
    }

    hl->outputs = outputs; // store the outputs for backpropagation
    return *hl;
}

float find_derivative(hidden_layer_node * node) {
    if(node->func == tanh_calc) {
        return tanh_derivative(node->output);
    }
    else if(node->func == relu_calc) {
        return relu_derivative(node->output);
    }
    else if(node->func == linear_calc) {
        return linear_derivative(node->output);
    }
    else {
        return 0;
    }
}

float * find_column_error_terms(hidden_layer * hl, int column) {
    float * error_terms = (float*)malloc( hl->no_of_nodes * sizeof(float) );
    for(int i = 0; i < hl->no_of_nodes; i++) {
        error_terms[i] = (hl->layer_weights[i].error_term[column]);
    }
    return error_terms;
}

float * get_column_error_terms(hidden_layer * hl, int column) {
    float * error_terms = (float*)malloc( hl->no_of_nodes * sizeof(float) );
    for(int i = 0; i < hl->no_of_nodes; i++) {
        error_terms[i] = (hl->layer_weights[i].error_term[column]);
    }
    return error_terms;
}

hidden_layer_node backward_prop_single_node(hidden_layer_node * node, float learning_rate, 
    float * targets, int targets_len) {
    //, float * prev_layer_weights, int prev_layer_weights_no) {
    
    float loss = 0;

    //std::cout << "Finding Loss" << std::endl;
    if(node->is_output_node == IS_OUTPUT_NODE) {
        //std::cout << "Output: " << node.output << std::endl;
        //std::cout << "Using MSE with target " << targets.at(0) << std::endl;
            
        loss = MSE_derivative(node->post_activation_output, targets[0]);
    }
    else {
        for(int k = 0; k < targets_len; k++) {
            loss += targets[k];
        }
    }

    for(int i = 0; i < node->weights_len; i++) {
        
        //std::cout << "Loss: " << loss << std::endl;
        //std::cout << "Output: " << node.output << std::endl;
        
        float err_term = find_derivative(node) * loss;
        //std::cout << "Beta: " << node.error_term.empty() << std::endl;
        node->error_term[i] = err_term * node->weights[i];
        

        //for(auto i : node.inputs) {
            //std::cout << "Input: " << i << std::endl;
        //}
        //std::cout << "Error Term: " << err_term << std::endl;
        
        float weight_change = learning_rate * node->inputs[i] * err_term;

        //std::cout << "Weight Change: " << weight_change << std::endl;
        node->weights[i] -= weight_change;
    }

    return *node;
}

hidden_layer backward_prop_layer(hidden_layer hl, float learning_rate, 
    float * targets, int targets_len, hidden_layer prev_layer) {

    if(hl.is_output_layer == IS_OUTPUT_LAYER) {
        for(int i = 0; i < hl.no_of_nodes; i++) {

            float * single_target = (float*)malloc(1 * sizeof(float));
            single_target[i] = targets[i];
            hl.layer_weights[i] = backward_prop_single_node(&hl.layer_weights[i], learning_rate, single_target, 1);

        }
    }
    else {
        //std::vector<float> prev_layer_weights = prev_layer.layer_weights ;
        for(int i = 0; i < hl.no_of_nodes; i++) {
            //std::cout << "getting layer weights" << std::endl;
            float * column_error_terms = find_column_error_terms(&prev_layer, i);
            //std::cout << "backwarding" << std::endl;
            hl.layer_weights[i] = backward_prop_single_node(&hl.layer_weights[i], learning_rate, column_error_terms, targets_len);
            //std::cout << "finished backwarding";
        }
    }

    return hl;
}


hidden_layer_node create_node(
    int weights_len,
    int err_term_len,
    float *initial_weights,
    float (*func)(float),
    int is_output_node
) {
    hidden_layer_node node = {0};

    node.weights = malloc(weights_len * sizeof(float));
    node.weights_len = weights_len;

    node.inputs = NULL;
    node.inputs_len = weights_len;

    node.error_term = calloc(err_term_len, sizeof(float));
    node.err_term_len = err_term_len;

    node.func = func;
    node.is_output_node = is_output_node;

    for(int i = 0; i < weights_len; i++) {
        node.weights[i] = initial_weights[i];
    }

    return node;
}


hidden_layer create_layer(
    int no_of_nodes,
    int weights_per_node,
    int err_term_len,
    float *initial_weights,
    float (*func)(float),
    int is_output_layer
) {
    hidden_layer hl = {0};

    hl.no_of_nodes = no_of_nodes;
    hl.is_output_layer = is_output_layer;

    hl.layer_weights = malloc(
        no_of_nodes * sizeof(hidden_layer_node)
    );

    for(int i = 0; i < no_of_nodes; i++) {

        hidden_layer_node node = {0};

        node.weights = malloc(weights_per_node * sizeof(float));
        node.weights_len = weights_per_node;

        node.inputs = NULL;
        node.inputs_len = weights_per_node;

        node.error_term = calloc(err_term_len, sizeof(float));
        node.err_term_len = err_term_len;

        node.func = func;
        node.is_output_node = is_output_layer;

        for(int j = 0; j < weights_per_node; j++) {
            node.weights[j] = initial_weights[i * weights_per_node + j];
        }

        hl.layer_weights[i] = node;
    }

    return hl;
}


int main() {

    // =====================================
    // TRAINING DATA
    // =====================================

    int size_of_training = 100;

    float *training_inputs = malloc(
        size_of_training * sizeof(float)
    );

    float *training_targets = malloc(
        size_of_training * sizeof(float)
    );

    printf("Generating Test Cases\n");

    int count = 100;

    for(int i = 0; i < count; i++) {

        training_inputs[i] = (float)i / 100.0;

        training_targets[i] =
            (float)(i * i) / (100.0 * 100.0);
    }

    float learning_rate = 0.1;


    // =====================================
    // CREATE HIDDEN LAYER 0
    // 3 NODES, 1 WEIGHT EACH
    // =====================================

    printf("Creating Layer 0\n");

    float h0_weights[] = {
        1.0,
        1.0,
        1.0
    };

    int h0_nodes = 3;
    int h0_weights_per_node = 1;
    int h0_error_terms_per_node = 1;

    hidden_layer h0 = create_layer(
        h0_nodes,
        h0_weights_per_node,
        h0_error_terms_per_node,
        h0_weights,
        tanh_calc,
        IS_HIDDEN_LAYER
    );


    // =====================================
    // CREATE HIDDEN LAYER 1
    // 3 NODES, 3 WEIGHTS EACH
    // =====================================

    printf("Creating Layer 1\n");

    float h1_weights[] = {
        1.0, 0.5, 0.5,
        1.0, 0.6, 0.4,
        1.0, 0.2, 0.1
    };

    int h1_nodes = 3;
    int h1_weights_per_node = 3;
    int h1_error_terms_per_node = 3;

    hidden_layer h1 = create_layer(
        h1_nodes,
        h1_weights_per_node,
        h1_error_terms_per_node,
        h1_weights,
        tanh_calc,
        IS_HIDDEN_LAYER
    );


    // =====================================
    // CREATE OUTPUT LAYER H2
    // 1 NODE, 3 WEIGHTS
    // =====================================

    printf("Creating Layer 2\n");

    float h2_weights[] = {
        1.0, 0.02, 0.9
    };

    int h2_nodes = 1;
    int h2_weights_per_node = 3;
    int h2_error_terms_per_node = 3;

    hidden_layer h2 = create_layer(
        h2_nodes,
        h2_weights_per_node,
        h2_error_terms_per_node,
        h2_weights,
        linear_calc,
        IS_OUTPUT_LAYER
    );


    printf("Layers Created\n");


    // =====================================
    // TRAINING
    // =====================================

    int epochs = 1000;

    hidden_layer null_layer = {0};

    for(int epoch = 0; epoch < epochs; epoch++) {

        if(epoch % 250 == 0) {

            printf("\nWeights after %d Epochs:\n", epoch);

            for(int i = 0; i < h2.no_of_nodes; i++) {

                for(int j = 0;
                    j < h2.layer_weights[i].weights_len;
                    j++) {

                    printf("%f\n",
                        h2.layer_weights[i].weights[j]);
                }
            }
        }

        for(int k = 0; k < size_of_training; k++) {

            // =================================
            // FORWARD PROPAGATION: H0
            // =================================

            float *input_values = &training_inputs[k];
            int input_values_len = 1;

            h0 = forward_pass_layer(
                &h0,
                input_values,
                input_values_len
            );


            // =================================
            // FORWARD PROPAGATION: H1
            // =================================

            float *h0_outputs = h0.outputs;
            int h0_outputs_len = h0.no_of_nodes;

            h1 = forward_pass_layer(
                &h1,
                h0_outputs,
                h0_outputs_len
            );


            // =================================
            // FORWARD PROPAGATION: H2
            // =================================

            float *h1_outputs = h1.outputs;
            int h1_outputs_len = h1.no_of_nodes;

            h2 = forward_pass_layer(
                &h2,
                h1_outputs,
                h1_outputs_len
            );


            if(epoch == 0 && k == 0) {

                printf(
                    "Very First Guess: %f\n",
                    h2.outputs[0] * 10000
                );
            }


            // =================================
            // BACKPROPAGATION: H2
            // =================================

            float *output_targets = &training_targets[k];
            int output_targets_len = 1;

            h2 = backward_prop_layer(
                h2,
                learning_rate,
                output_targets,
                output_targets_len,
                null_layer
            );


            // =================================
            // BACKPROPAGATION: H1
            // =================================

            float *h2_error_column = get_column_error_terms(
                &h2,
                0
            );

            int h2_error_column_len = h2.no_of_nodes;

            h1 = backward_prop_layer(
                h1,
                learning_rate,
                h2_error_column,
                h2_error_column_len,
                h2
            );

            free(h2_error_column);


            // =================================
            // BACKPROPAGATION: H0
            // =================================

            float *h1_error_column = get_column_error_terms(
                &h1,
                0
            );

            int h1_error_column_len = h1.no_of_nodes;

            h0 = backward_prop_layer(
                h0,
                learning_rate,
                h1_error_column,
                h1_error_column_len,
                h1
            );

            free(h1_error_column);

        }
    }


    // =====================================
    // FINAL WEIGHTS
    // =====================================

    printf("\nWeights after 1000 Epochs\n");

    hidden_layer *layers[] = {
        &h0,
        &h1,
        &h2
    };

    for(int l = 0; l < 3; l++) {

        printf("Layer %d:\n", l);

        for(int i = 0; i < layers[l]->no_of_nodes; i++) {

            printf("Node %d:\n", i);

            for(int j = 0;
                j < layers[l]->layer_weights[i].weights_len;
                j++) {

                printf("%f\n",
                    layers[l]->layer_weights[i].weights[j]);
            }
        }
    }


    // =====================================
    // ACCURACY CHECK
    // =====================================

    printf("\nAccuracy Check\n");

    int test_index = 33;

    float *test_input = &training_inputs[test_index];
    int test_input_len = 1;

    h0 = forward_pass_layer(
        &h0,
        test_input,
        test_input_len
    );

    printf("H0 Outputs:\n");

    for(int i = 0; i < h0.no_of_nodes; i++) {
        printf("%f\n", h0.outputs[i]);
    }


    float *test_h0_outputs = h0.outputs;
    int test_h0_outputs_len = h0.no_of_nodes;

    h1 = forward_pass_layer(
        &h1,
        test_h0_outputs,
        test_h0_outputs_len
    );

    printf("H1 Outputs:\n");

    for(int i = 0; i < h1.no_of_nodes; i++) {
        printf("%f\n", h1.outputs[i]);
    }


    float *test_h1_outputs = h1.outputs;
    int test_h1_outputs_len = h1.no_of_nodes;

    h2 = forward_pass_layer(
        &h2,
        test_h1_outputs,
        test_h1_outputs_len
    );


    float predicted_value = h2.outputs[0] * 10000;
    float expected_value = training_targets[test_index] * 10000;

    printf("Predicted Output: %f\n", predicted_value);
    printf("Expected Output: %f\n", expected_value);

    printf(
        "Absolute Error: %f\n",
        fabsf(predicted_value - expected_value)
    );


    // =====================================
    // CLEANUP
    // =====================================

    for(int l = 0; l < 3; l++) {

        for(int i = 0; i < layers[l]->no_of_nodes; i++) {

            free(layers[l]->layer_weights[i].weights);
            free(layers[l]->layer_weights[i].error_term);
        }

        free(layers[l]->layer_weights);
        free(layers[l]->outputs);
    }

    free(training_inputs);
    free(training_targets);

    return 0;
}


/*
float inputs [] = {1.0, 2.0, 3.0}; // three inputs
    float targets [] = {1.0, 2.0}; 

    int size_of_training = 100;
    float * training_inputs = (float*)malloc(size_of_training * sizeof(float)); 
    float * training_targets = (float*)malloc(size_of_training * sizeof(float)); 

    printf("Generating Test Cases\n");
    int count = 100;
    for(int i = 0; i < count; i++) {
        //std::cout << training_inputs.at(i).at(i) << std::endl;;
        training_inputs[i] = (float)i / 100.0;
        training_targets[i] = (float)(i * i) / (100.0 * 100.0);

    }

    float learning_rate = 0.1; 

    printf("creating Layer 1 \n");
    int layer_zero_input_size = 1;
    int layer_zero_output_size = 3; 
    hidden_layer_node h0_1;
    h0_1.weights = (float*)malloc(layer_zero_input_size * sizeof(float));
    h0_1.weights[0] = 1.0; 
    h0_1.weights_len = layer_zero_input_size;
    h0_1.inputs_len = layer_zero_input_size;
    h0_1.func = tanh_calc; 
    h0_1.is_output_node = IS_HIDDEN_NODE; // this is a hidden node
    h0_1.err_term_len = layer_zero_output_size;
    hidden_layer_node h0_2;
    h0_2.weights = (float*)malloc(layer_zero_input_size * sizeof(float));
    h0_2.weights[0] = 1.0; 
    h0_2.weights_len = layer_zero_input_size;
    h0_2.inputs_len = layer_zero_input_size;
    h0_2.func = tanh_calc; 
    h0_2.is_output_node = IS_HIDDEN_NODE; // this is a hidden node
    h0_2.err_term_len = layer_zero_output_size;
    hidden_layer_node h0_3;
    h0_3.weights = (float*)malloc(layer_zero_input_size * sizeof(float));
    h0_3.weights[0] = 1.0; 
    h0_3.weights_len = layer_zero_input_size;
    h0_3.inputs_len = layer_zero_input_size;
    h0_3.func = tanh_calc; 
    h0_3.is_output_node = IS_HIDDEN_NODE; // this is a hidden node
    h0_3.err_term_len = layer_zero_output_size;

    hidden_layer h0;
    int h0_size = 3;
    h0.layer_weights = (hidden_layer_node *)malloc( h0_size * sizeof(hidden_layer_node));
    hidden_layer_node h0_x [] = {h0_1, h0_2, h0_3};
    h0.layer_weights = h0_x;
    h0.is_output_layer = IS_HIDDEN_LAYER;
    h0.no_of_nodes = h0_size;


    hidden_layer_node h1_1;
    int layer_one_input_size = 3;
    int layer_one_output_size = 1;
    h1_1.weights = (float*)malloc(layer_one_input_size * sizeof(float));
    h1_1.weights[0] = 0.5;
    h1_1.weights[1] = 0.5;
    h1_1.weights[2] = 0.5;
    h1_1.weights_len = layer_one_input_size;
    h1_1.inputs_len = layer_one_input_size;
    h1_1.func = tanh_calc; 
    h1_1.is_output_node = IS_OUTPUT_NODE; // this is a hidden node
    h1_1.err_term_len = layer_one_output_size;

    hidden_layer h1;
    int h1_size = 1;
    h1.layer_weights = (hidden_layer_node *)malloc( h1_size * sizeof(hidden_layer_node));
    hidden_layer_node h1_x [] = {h1_1};
    h1.layer_weights = h1_x;
    h1.is_output_layer = IS_OUTPUT_LAYER;
    h1.no_of_nodes = h1_size;

    int epochs = 1000;
    hidden_layer null_layer;
    for(int i = 0; i < epochs; i++) {
        if(i % 250 == 0 || i == 0) {
            printf("Weights after %d Epochs: \n");
            for(int a = 0; a < h1.no_of_nodes; a++) {
                for(int b = 0; b <h1.layer_weights[a].weights_len; b++) {
                    printf("%f \n", h1.layer_weights[a].weights[b]);

                }
            }
        }
        for(int k = 0; k < size_of_training; k++) {
            
            //std::cout << "first layer" << std::endl;
            h0 = forward_pass_layer(&h0, &training_inputs[k], 1);
            //std::cout << "second layer" << std::endl;
            h1 = forward_pass_layer(&h1, h0.outputs, h0.no_of_nodes);
            //std::cout << "third layer" << std::endl;
            //h3 = forward_pass_layer(h3, h1.outputs);

            if(k == 0 && i == 0) {
                printf("Very First Guess: %f \n", h1.outputs[0] * 100 * 100);
            }

            
            //std::cout << "backprop third layer" << std::endl;
            h1 = backward_prop_layer(h1, learning_rate, &training_targets[k], 1, null_layer);
            
            //std::cout << "backprop second layer: getting error column" << std::endl;
            
            float * error_column = (float*)malloc(h1.no_of_nodes * sizeof(float));
            for(int j = 0; j < h1.no_of_nodes; j++) {
                error_column = get_column_error_terms(&h1, j);
            }

            printf("Starting Backprop 1");
            //std::cout << "backprop second layer: calculating" << std::endl;
            h0 = backward_prop_layer(h0, learning_rate, error_column, h1.no_of_nodes, h1);
            printf("End of Backprop 1");

        }
        
    }

/*
    printf("creating Layer 1");
    int layer_zero_input_size = 1;
    int layer_zero_output_size = 3; 
    hidden_layer_node h0_1;
    h0_1.weights = (float*)malloc(1 * sizeof(float));
    h0_1.weights[0] = 1.0; 
    h0_1.weights_len = 1;
    h0_1.func = tanh_calc; 
    h0_1.is_output_node = IS_HIDDEN_NODE; // this is a hidden node
    hidden_layer_node h0_2;
    h0_2.weights = {1.0}; // nodes with 3 weights for 3 inputs
    h0_2.func = tanh_calc; // activation function for this node
    h0_2.is_output_node = IS_HIDDEN_NODE; // this is a hidden node
    hidden_layer_node h0_3;
    h0_3.weights = {1.0}; // nodes with 3 weights for 3 inputs
    h0_3.func = tanh_calc; // activation function for this node
    h0_3.is_output_node = IS_HIDDEN_NODE; // this is a hidden node

    hidden_layer h0;
    h0.layer_weights = {h0_1, h0_2, h0_3};
    h0.is_output_layer = IS_HIDDEN_LAYER;

    hidden_layer_node h1_1;
    h1_1.weights = {1.0, 0.5, 0.5}; // nodes with 3 weights for 3 inputs
    h1_1.func = tanh_calc; // activation function for this node
    h1_1.is_output_node = IS_HIDDEN_NODE; // this is a hidden node
    hidden_layer_node h1_2;
    h1_2.weights = {1.0, 0.6, 0.4};
    h1_2.func = tanh_calc; // activation function for this node
    h1_2.is_output_node = IS_HIDDEN_NODE; // this is a hidden node
    hidden_layer_node h1_3;
    h1_3.weights = {1.0, 0.2, 0.1};
    h1_3.func = tanh_calc; // activation function for this node
    h1_3.is_output_node = IS_HIDDEN_NODE; // this is a hidden node

    hidden_layer h1;
    h1.layer_weights = {h1_1, h1_2, h1_3}; // 3 nodes in this layer
    h1.is_output_layer = IS_HIDDEN_LAYER; // this is a hidden layer

    hidden_layer_node h3_1;
    h3_1.weights = {1.0, 0.02, 0.9}; 
    h3_1.func = linear_calc; // activation function for this node
    h3_1.is_output_node = IS_OUTPUT_NODE; // this is a hidden node
    hidden_layer_node h3_2;
    h3_2.weights = {1.0, 2.0, 2.0};
    h3_2.func = linear_calc; // activation function for this node
    h3_2.is_output_node = IS_OUTPUT_NODE; // this is a hidden node
    hidden_layer_node h3_3;
    h3_3.weights = {1.0, 2.0, 1.0};
    h3_3.func = linear_calc; // activation function for this node
    h3_3.is_output_node = IS_OUTPUT_NODE; // this is an output node

    hidden_layer h3;
    h3.layer_weights = {h3_1};//, h3_2}; // only 2 nodes this time
    h3.is_output_layer = IS_OUTPUT_LAYER; // this is a hidden layer
    
    std::cout << "Layers Created" << std::endl;

    int epochs = 1000;
    for(int i = 0; i < epochs; i++) {
        if(i % 250 == 0 || i == 0) {
            std::cout << "Weights after " << i << " Epochs" << std::endl;
            for(auto a : h3.layer_weights) {
                std::cout << "Node " << std::endl;
                for(auto b : a.weights) {
                    std::cout << b << std::endl;

                }
            }
        }
        for(int k = 0; k < size_of_training; k++) {
            
            //std::cout << "first layer" << std::endl;
            h0 = forward_pass_layer(&h0, &training_inputs[k], size_of_training);
            //std::cout << "second layer" << std::endl;
            h1 = forward_pass_layer(&h1, h0.outputs);
            //std::cout << "third layer" << std::endl;
            h3 = forward_pass_layer(h3, h1.outputs);

            if(k == 0 && i == 0) {
                std::cout << h3.outputs.at(0) * 100 * 100 << std::endl;
            }

            //std::cout << "backprop third layer" << std::endl;
            h3 = backward_prop_layer(h3, learning_rate, training_targets.at(k));
            //std::cout << "backprop second layer: getting error column" << std::endl;
            std::vector<float> error_column = std::vector<float>();
            for(int j = 0; j < h3.layer_weights.size(); j++) {
                error_column = get_column_error_terms(h3, j);
            }
            //std::cout << "backprop second layer: calculating" << std::endl;
            h1 = backward_prop_layer(h1, learning_rate, error_column, h3);

            //std::cout << "backprop first layer: getting error column" << std::endl;
            for(int j = 0; j < h1.layer_weights.size(); j++) {
                error_column = get_column_error_terms(h1, j);
            }
            h0 = backward_prop_layer(h0, learning_rate, error_column, h1);
        }
        
    }

    std::cout << "Weights after 1000 Epochs" << std::endl;
    for(auto i : h3.layer_weights) {
        std::cout << "Node " << std::endl;
        for(auto j : i.weights) {
            std::cout << j << std::endl;

        }
    }

    std::cout << "Accuracy Check" << std::endl;
    h0 = forward_pass_layer(h0, training_inputs.at(33));
    h1 = forward_pass_layer(h1, h0.outputs);
    h3 = forward_pass_layer(h3, h1.outputs);
    
    std::cout << h3.outputs.at(0) * 100 * 100 << std::endl;

    */

    /*

    Testing

    h1 = forward_pass_layer(h1, inputs); // inputs to hidden layer 1
    h2 = forward_pass_layer(h2, h1.outputs); // outputs from previous layer go to hidden layer 2
    std::vector<float> outputs = h2.outputs;
    std::cout << "Outputs" << std::endl;
    for(auto o : outputs) {
        std::cout << o << std::endl;
    }

    std::cout << "Backpropagation" << std::endl;
    for(auto i : h3_2.weights) {
        std::cout << i << std::endl;
    }
    std::cout << "Inputs" << std::endl;
    for(auto i : h2.layer_weights.at(1).inputs) {
        std::cout << i << std::endl;

    }

    h2.layer_weights.at(1) = backward_prop_single_node(h2.layer_weights.at(1), learning_rate, h1.outputs);

    std::cout << "Done" << std::endl;
    for(auto i : h2.layer_weights.at(1).weights) {
        std::cout << i << std::endl;
    }


    std::cout << "Backpropagation Layer: H2" << std::endl;
    h2 = backward_prop_layer(h2, learning_rate, targets);
    h1 = backward_prop_layer(h1, learning_rate, targets, h2);

    std::cout << "Reults of Back Propagation" << std::endl;
    for(auto i : h2.layer_weights) {
        std::cout << "Node " << std::endl;
        for(auto j : i.weights) {
            std::cout << j << std::endl;

        }
    }

    int epochs = 1000;
    for(int i = 0; i < epochs; i++) {
        for(int k = 0; k < training_inputs.size(); k++) {
            h1 = forward_pass_layer(h1, training_inputs.at(k));
            h2 = forward_pass_layer(h2, h1.outputs);
            h2 = backward_prop_layer(h2, learning_rate, training_targets.at(k));
            h1 = backward_prop_layer(h1, learning_rate, get_column_error_terms(h2, k), h2);
        }
    }

    std::cout << "Reults after 1000 Epochs" << std::endl;
    for(auto i : h2.layer_weights) {
        std::cout << "Node " << std::endl;
        for(auto j : i.weights) {
            std::cout << j << std::endl;

        }
    }

    */
