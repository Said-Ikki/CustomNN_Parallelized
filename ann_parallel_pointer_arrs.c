#include <stdio.h>
#include <math.h>
#include <stdlib.h>

#include <mpi.h>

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

    int * recvcounts = (int*)malloc(number_of_procs * sizeof(int));
    int * displs = (int*)malloc(number_of_procs * sizeof(int));
    for(int r = 0; r < number_of_procs; r++) {
        int first = (int)((r       * hl->no_of_nodes) / number_of_procs);
        int last  = (int)(((r + 1) * hl->no_of_nodes) / number_of_procs);
        displs[r]     = first;
        recvcounts[r] = last - first;
    }

    int start = displs[proc_id];
    int end   = start + recvcounts[proc_id];
    
    float * outputs = (float*)malloc( ((end - start) > 0 ? end - start : 1 ) * sizeof(float));
    if(hl->outputs == NULL) {
        hl->outputs = (float*)malloc(hl->no_of_nodes * sizeof(float));
    }    

    for(int i = start; i < end; i++) { // for all nodes
        //printf("Size of Layers: %d \n", hl.layer_weights.at(i).weights.size());
        float (*func)(float) = hl->layer_weights[i].func; // get the activation function for this node
        hl->layer_weights[i].output = forward_pass_single_node(hl->layer_weights[i].weights, hl->layer_weights[i].weights_len, inputs, inputs_len, func);
        hl->layer_weights[i].post_activation_output = hl->layer_weights[i].func(hl->layer_weights[i].output);
        hl->layer_weights[i].inputs = inputs; // store the inputs for backpropagation
        outputs[i - start] = (hl->layer_weights[i].post_activation_output); // get the node output thing
        //std::cout << outputs.back() << std::endl;
    }


    MPI_Allgatherv(outputs, end - start, MPI_FLOAT,
                   hl->outputs, recvcounts, displs, MPI_FLOAT,
                   MPI_COMM_WORLD);

    //hl->outputs = outputs; // store the outputs for backpropagation

    free(recvcounts);
    free(displs);
    free(outputs);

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



void synchronize_layer_data(hidden_layer *hl, int sync_weights) {

    int *recvcounts = malloc(number_of_procs * sizeof(int));
    int *displs = malloc(number_of_procs * sizeof(int));

    if(recvcounts == NULL || displs == NULL) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Calculate the amount of data owned by each process.
    for(int r = 0; r < number_of_procs; r++) {

        int first = (r * hl->no_of_nodes) / number_of_procs;
        int last  = ((r + 1) * hl->no_of_nodes) / number_of_procs;

        int count = 0;

        for(int i = first; i < last; i++) {

            if(sync_weights) {
                count += hl->layer_weights[i].weights_len;
            }
            else {
                count += hl->layer_weights[i].err_term_len;
            }
        }

        recvcounts[r] = count;
    }

    // Calculate displacements.
    int total_count = 0;

    for(int r = 0; r < number_of_procs; r++) {

        displs[r] = total_count;

        total_count += recvcounts[r];
    }

    // Determine locally owned nodes.
    int start = (proc_id * hl->no_of_nodes) / number_of_procs;
    int end   = ((proc_id + 1) * hl->no_of_nodes) / number_of_procs;

    int local_count = recvcounts[proc_id];

    // Allocate local and global buffers.
    float *local_data = malloc(
        (local_count > 0 ? local_count : 1) * sizeof(float)
    );

    float *all_data = malloc(
        (total_count > 0 ? total_count : 1) * sizeof(float)
    );

    if(local_data == NULL || all_data == NULL) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Pack locally owned nodes.
    int index = 0;

    for(int i = start; i < end; i++) {

        float *source;

        int length;

        if(sync_weights) {
            source = hl->layer_weights[i].weights;
            length = hl->layer_weights[i].weights_len;
        }
        else {
            source = hl->layer_weights[i].error_term;
            length = hl->layer_weights[i].err_term_len;
        }

        for(int j = 0; j < length; j++) {
            local_data[index++] = source[j];
        }
    }

    // Synchronize data from every process.
    int result = MPI_Allgatherv(
        local_data,
        local_count,
        MPI_FLOAT,
        all_data,
        recvcounts,
        displs,
        MPI_FLOAT,
        MPI_COMM_WORLD
    );

    if(result != MPI_SUCCESS) {

        fprintf(stderr,
                "Process %d: MPI_Allgatherv failed\n",
                proc_id);

        MPI_Abort(MPI_COMM_WORLD, result);
    }

    // Unpack gathered data into the complete local network.
    index = 0;

    for(int i = 0; i < hl->no_of_nodes; i++) {

        float *destination;

        int length;

        if(sync_weights) {
            destination = hl->layer_weights[i].weights;
            length = hl->layer_weights[i].weights_len;
        }
        else {
            destination = hl->layer_weights[i].error_term;
            length = hl->layer_weights[i].err_term_len;
        }

        for(int j = 0; j < length; j++) {
            destination[j] = all_data[index++];
        }
    }

    free(local_data);
    free(all_data);
    free(recvcounts);
    free(displs);
}


// Synchronize error terms.
void synchronize_layer_error_terms(hidden_layer *hl) {
    synchronize_layer_data(hl, 0);
}


// Synchronize weights.
void synchronize_layer_weights(hidden_layer *hl) {
    synchronize_layer_data(hl, 1);
}



hidden_layer backward_prop_layer(hidden_layer hl, float learning_rate, 
    float * targets, int targets_len, hidden_layer prev_layer) {

    int start = (proc_id * hl.no_of_nodes) / number_of_procs;
    int end = ((proc_id + 1) * hl.no_of_nodes) / number_of_procs;

    if(hl.is_output_layer == IS_OUTPUT_LAYER) {
        for(int i = start; i < end; i++) {

            float * single_target = (float*)malloc(1 * sizeof(float));
            single_target[0] = targets[i];
            hl.layer_weights[i] = backward_prop_single_node(&hl.layer_weights[i], learning_rate, single_target, 1);
            free(single_target);

        }
    }
    else {
        //std::vector<float> prev_layer_weights = prev_layer.layer_weights ;
        for(int i = start; i < end; i++) {
            //std::cout << "getting layer weights" << std::endl;
            float * column_error_terms = find_column_error_terms(&prev_layer, i);
            //std::cout << "backwarding" << std::endl;
            hl.layer_weights[i] = backward_prop_single_node(&hl.layer_weights[i], learning_rate, column_error_terms, targets_len);
            //std::cout << "finished backwarding";
            free(column_error_terms);
        }
    }

    synchronize_layer_error_terms(&hl);
    synchronize_layer_weights(&hl);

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
    hl.outputs = NULL;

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



int main(int argc, char **argv) {

    MPI_Init(&argc, &argv);

    MPI_Comm_size(MPI_COMM_WORLD, &number_of_procs);
    MPI_Comm_rank(MPI_COMM_WORLD, &proc_id);

    MPI_Comm_set_errhandler(
        MPI_COMM_WORLD,
        MPI_ERRORS_RETURN
    );

    // =====================================
    // CONFIGURATION
    // =====================================

    const int LAYER_COUNT = 8;
    const int NODES_PER_LAYER = 20;
    const int TRAINING_SIZE = 100;
    const int EPOCHS = 1000;

    const float LEARNING_RATE = 0.1f;

    // =====================================
    // TRAINING DATA
    // =====================================

    float *training_inputs =
        malloc(TRAINING_SIZE * sizeof(float));

    float *training_targets =
        malloc(TRAINING_SIZE * sizeof(float));

    if(training_inputs == NULL || training_targets == NULL) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    for(int i = 0; i < TRAINING_SIZE; i++) {

        training_inputs[i] = (float)i / TRAINING_SIZE;

        training_targets[i] =
            training_inputs[i] * training_inputs[i];
    }

    // =====================================
    // INITIALIZE NETWORK
    // =====================================

    hidden_layer *layers =
        calloc(LAYER_COUNT, sizeof(hidden_layer));

    float *initial_weights =
        malloc(NODES_PER_LAYER * NODES_PER_LAYER * sizeof(float));

    float *first_layer_weights =
        malloc(NODES_PER_LAYER * sizeof(float));

    if(layers == NULL ||
       initial_weights == NULL ||
       first_layer_weights == NULL) {

        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Identical initialization on every process.
    srand(1234);

    for(int i = 0; i < NODES_PER_LAYER * NODES_PER_LAYER; i++) {

        initial_weights[i] =
            ((float)rand() / RAND_MAX - 0.5f) * 0.2f;
    }

    for(int i = 0; i < NODES_PER_LAYER; i++) {
        first_layer_weights[i] = initial_weights[i];
    }

    for(int l = 0; l < LAYER_COUNT; l++) {

        int weights_per_node =
            (l == 0) ? 1 : NODES_PER_LAYER;

        int error_terms_per_node = weights_per_node;

        int is_output_layer =
            (l == LAYER_COUNT - 1)
            ? IS_OUTPUT_LAYER
            : IS_HIDDEN_LAYER;

        float (*activation)(float) =
            (l == LAYER_COUNT - 1)
            ? linear_calc
            : tanh_calc;

        float *weights =
            (l == 0) ? first_layer_weights : initial_weights;

        layers[l] = create_layer(
            NODES_PER_LAYER,
            weights_per_node,
            error_terms_per_node,
            weights,
            activation,
            is_output_layer
        );
    }

    free(initial_weights);
    free(first_layer_weights);

    // =====================================
    // START TIMER
    // =====================================

    MPI_Barrier(MPI_COMM_WORLD);

    double start_time = MPI_Wtime();

    // =====================================
    // TRAINING
    // =====================================

    for(int epoch = 0; epoch < EPOCHS; epoch++) {

        for(int k = 0; k < TRAINING_SIZE; k++) {

            // -----------------------------
            // FORWARD PROPAGATION
            // -----------------------------

            float *current_inputs = &training_inputs[k];

            int current_inputs_len = 1;

            for(int l = 0; l < LAYER_COUNT; l++) {

                layers[l] = forward_pass_layer(
                    &layers[l],
                    current_inputs,
                    current_inputs_len
                );

                current_inputs = layers[l].outputs;

                current_inputs_len = layers[l].no_of_nodes;
            }

            // -----------------------------
            // BACKPROPAGATION
            // -----------------------------

            float *current_targets = &training_targets[k];

            int current_targets_len = 1;

            for(int l = LAYER_COUNT - 1; l >= 0; l--) {

                hidden_layer prev_layer = {0};

                if(l < LAYER_COUNT - 1) {

                    prev_layer = layers[l + 1];

                    current_targets =
                        get_column_error_terms(&prev_layer, 0);

                    current_targets_len = prev_layer.no_of_nodes;
                }

                layers[l] = backward_prop_layer(
                    layers[l],
                    LEARNING_RATE,
                    current_targets,
                    current_targets_len,
                    prev_layer
                );

                if(l < LAYER_COUNT - 1) {
                    free(current_targets);
                }
            }
        }
    }

    // =====================================
    // STOP TIMER
    // =====================================

    MPI_Barrier(MPI_COMM_WORLD);

    double end_time = MPI_Wtime();

    double elapsed_time = end_time - start_time;

    double maximum_time = 0.0;

    MPI_Reduce(
        &elapsed_time,
        &maximum_time,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    if(proc_id == 0) {

        printf("Completed %d epochs\n", EPOCHS);

        printf("Training time: %.6f seconds\n", maximum_time);
    }

    // =====================================
    // CLEANUP
    // =====================================

    for(int l = 0; l < LAYER_COUNT; l++) {

        for(int i = 0; i < layers[l].no_of_nodes; i++) {

            free(layers[l].layer_weights[i].weights);

            free(layers[l].layer_weights[i].error_term);
        }

        free(layers[l].layer_weights);

        free(layers[l].outputs);
    }

    free(layers);

    free(training_inputs);

    free(training_targets);

    MPI_Finalize();

    return 0;
}

/*

cl.exe /EHsc /MD "/IC:\Program Files (x86)\Microsoft SDKs\MPI\Include" ann_parallel_pointer_arrs.c /Fe:ann_parallel_pointer_arrs.exe /link "/LIBPATH:C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64" msmpi.lib

mpiexec -n 2 ann_parallel_pointer_arrs.exe

compile on wesley
/opt/mpich2/gnu/bin/mpicc -std=c99 ann_parallel_pointer_arrs.c -o ann_parallel_pointer_arrs 

run on wesley
qsub -l nodes=1:ppn=1 ./scr.sh

remove extra files
rm script_exec.sh.e728839 script_a4.sh.o728839

*/

/*

int main(int argc, char **argv) {

    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &number_of_procs);
    MPI_Comm_rank(MPI_COMM_WORLD, &proc_id);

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

    MPI_Finalize();

    return 0;
}

*/