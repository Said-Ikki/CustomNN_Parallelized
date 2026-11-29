#include <stdio.h>
#include <stdlib.h>
#include <cmath>

int main(int argc, char **argv) { 

    float p_arr [] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0};

    float a = 0.001513 * 1000; // communication value found in a previous assignment 
    // multiplied by 1000 as a method of overestimating the delay
    float B = 3392130257; // bandwidth found in previous assignment

    float layer_count = 8.0; 
    float nodes_and_weights = 20.0;
    
    float epochs = 1000; 
    float time_to_complete_on_1p = 1134; 

    // the x-value is the time it takes to complete 1 computation of 1 weight  on 1 node
    // if we take the single processor time, divide it by the number of layers, nodes, weights, and epochs
    // we may approach some type of time it for one x-value
    float x = time_to_complete_on_1p/(layer_count * nodes_and_weights * nodes_and_weights * epochs);

    for(int p = 0; p < sizeof(p_arr)/sizeof(p_arr[0]); p++) {
        float time = (x*((layer_count * nodes_and_weights * nodes_and_weights)/p_arr[p]) + (8)*(a * log(p_arr[p]) + (8 * layer_count)*(p-1))/B*p_arr[p] ) * epochs;
        printf("Proc Count: %.0f  Estimate: %f \n", p_arr[p], time);
    }
    

}