/**
* Copyright (C) 2019-2021 Xilinx, Inc
* SPDX-License-Identifier: MIT
*/

/*******************************************************************************
Description:
    This matrix multiplication example uses the dataflow optimization
    (load/compute/store) to pipeline functions for better performance. Unlike
    vector addition, matrix multiplication requires buffering the input
    matrices in local memory (BRAMs) before computation can begin.
                                       _____________
                                      |             |<----- Matrix A from Global Memory
                                      | read_matrix |
                                      |_____________|-----> a_stream
                                       _____________
                                      |             |<----- Matrix B from Global Memory
                                      | read_matrix |
                                      |_____________|-----> b_stream
                                       _____________
                   a_stream --------->|             |
                                      | compute_mult|-----> c_stream
                   b_stream --------->|_____________|
                                       _____________
                                      |             |<---- c_stream
                                      | write_result|
                                      |_____________|-----> Matrix C to Global Memory
*******************************************************************************/

#include <hls_stream.h>

// Matrix dimensions must match the host code.
#define MATRIX_SIZE 64

// TRIPCOUNT identifier for loop analysis
const int c_size = MATRIX_SIZE;

/**
 * @brief Reads a matrix from global memory into a stream.
 */
static void read_matrix(const int* matrix_in, hls::stream<int>& matrix_stream, int size) {
// This loop will be pipelined automatically by Vitis HLS.
mem_read:
    for (int i = 0; i < size * size; i++) {
#pragma HLS LOOP_TRIPCOUNT min = c_size*c_size max = c_size*c_size
        matrix_stream << matrix_in[i];
    }
}

/**
 * @brief Performs matrix multiplication after buffering inputs from streams.
 */
static void compute_mult(hls::stream<int>& a_stream,
                         hls::stream<int>& b_stream,
                         hls::stream<int>& c_stream,
                         int size) {
    // Local buffers (BRAMs) to store matrices for computation.
    int local_a[MATRIX_SIZE][MATRIX_SIZE];
    int local_b[MATRIX_SIZE][MATRIX_SIZE];
    // Partitioning arrays allows for parallel access, improving performance.
#pragma HLS ARRAY_PARTITION variable = local_b complete dim = 2
#pragma HLS ARRAY_PARTITION variable = local_a complete dim = 2

// Read matrix A from stream into local memory.
read_a_bram:
    for (int i = 0; i < size * size; i++) {
#pragma HLS LOOP_TRIPCOUNT min = c_size*c_size max = c_size*c_size
        local_a[i / size][i % size] = a_stream.read();
    }

// Read matrix B from stream into local memory.
read_b_bram:
    for (int i = 0; i < size * size; i++) {
#pragma HLS LOOP_TRIPCOUNT min = c_size*c_size max = c_size*c_size
        local_b[i / size][i % size] = b_stream.read();
    }

// Perform matrix multiplication and stream out the result.
mmult_loop:
    for (int r = 0; r < size; r++) {
        for (int c = 0; c < size; c++) {
#pragma HLS LOOP_TRIPCOUNT min = c_size*c_size max = c_size*c_size
            int result = 0;
            for (int k = 0; k < size; k++) {
#pragma HLS PIPELINE
                result += local_a[r][k] * local_b[k][c];
            }
            c_stream << result;
        }
    }
}

/**
 * @brief Writes the result matrix from a stream to global memory.
 */
static void write_result(int* matrix_out, hls::stream<int>& c_stream, int size) {
mem_write:
    for (int i = 0; i < size * size; i++) {
#pragma HLS LOOP_TRIPCOUNT min = c_size*c_size max = c_size*c_size
        matrix_out[i] = c_stream.read();
    }
}

extern "C" {
/*
    Matrix Multiplication Kernel using Dataflow
    Arguments:
        a    (input)  --> Input Matrix A
        b    (input)  --> Input Matrix B
        c    (output) --> Output Matrix C
        size (input)  --> Dimension of the square matrix
*/
void mmult(const int* a, const int* b, int* c, int size) {
    static hls::stream<int> a_stream("a_stream");
    static hls::stream<int> b_stream("b_stream");
    static hls::stream<int> c_stream("c_stream");

    // Map ports to different global memory banks for parallel access.
#pragma HLS INTERFACE m_axi port = a offset = slave bundle = gmem0
#pragma HLS INTERFACE m_axi port = b offset = slave bundle = gmem1
#pragma HLS INTERFACE m_axi port = c offset = slave bundle = gmem2

    // Map scalar arguments and control signals to a separate control bus.
#pragma HLS INTERFACE s_axilite port = a
#pragma HLS INTERFACE s_axilite port = b
#pragma HLS INTERFACE s_axilite port = c
#pragma HLS INTERFACE s_axilite port = size
#pragma HLS INTERFACE s_axilite port = return

#pragma HLS dataflow
    // Dataflow allows these functions to run concurrently, forming a pipeline.
    read_matrix(a, a_stream, size);
    read_matrix(b, b_stream, size);
    compute_mult(a_stream, b_stream, c_stream, size);
    write_result(c, c_stream, size);
}
}