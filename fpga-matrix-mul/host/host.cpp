/**
* Copyright (C) 2019-2021 Xilinx, Inc
* SPDX-License-Identifier: MIT
*
* Licensed under the Apache License, Version 2.0 (the "License"). You may
* not use this file except in compliance with the License. A copy of the
* License is located at
*
* http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
* WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
* License for the specific language governing permissions and limitations
* under the License.
*/

#include "cmdlineparser.h"
#include <iostream>
#include <cstring>
#include <vector>

// XRT includes
#include "experimental/xrt_bo.h"
#include "experimental/xrt_device.h"
#include "experimental/xrt_kernel.h"

// Define matrix dimensions. Using a power of 2 is often good for performance.
#define MATRIX_SIZE 64

int main(int argc, char** argv) {
    // Command Line Parser
    sda::utils::CmdLineParser parser;

    // Switches
    //**************//"<Full Arg>",  "<Short Arg>", "<Description>", "<Default>"
    parser.addSwitch("--xclbin_file", "-x", "input binary file string", "");
    parser.addSwitch("--device_id", "-d", "device index", "0");
    parser.parse(argc, argv);

    // Read settings
    std::string binaryFile = parser.value("xclbin_file");
    int device_index = stoi(parser.value("device_id"));

    if (argc < 3) {
        parser.printHelp();
        return EXIT_FAILURE;
    }

    std::cout << "Open the device " << device_index << std::endl;
    auto device = xrt::device(device_index);
    std::cout << "Load the xclbin " << binaryFile << std::endl;
    auto uuid = device.load_xclbin(binaryFile);

    // Calculate matrix size in bytes
    size_t matrix_elements = MATRIX_SIZE * MATRIX_SIZE;
    size_t matrix_size_bytes = sizeof(int) * matrix_elements;

    // The kernel name must match the name in your .xclbin file
    auto krnl = xrt::kernel(device, uuid, "mmult");

    std::cout << "Allocate Buffers in Global Memory for A, B, and C\n";
    auto bo_A = xrt::bo(device, matrix_size_bytes, krnl.group_id(0)); // Input Matrix A
    auto bo_B = xrt::bo(device, matrix_size_bytes, krnl.group_id(1)); // Input Matrix B
    auto bo_C = xrt::bo(device, matrix_size_bytes, krnl.group_id(2)); // Output Matrix C

    // Map the contents of the buffer objects into host memory
    auto bo_A_map = bo_A.map<int*>();
    auto bo_B_map = bo_B.map<int*>();
    auto bo_C_map = bo_C.map<int*>();

    // Initialize the input matrices A and B with test data
    for (size_t i = 0; i < matrix_elements; ++i) {
        bo_A_map[i] = i % MATRIX_SIZE; // Simple pattern
        bo_B_map[i] = i / MATRIX_SIZE; // Simple pattern
    }

    // Create the reference result on the CPU
    std::vector<int> bufReference(matrix_elements);
    std::cout << "Calculating reference result on CPU...\n";
    for (int row = 0; row < MATRIX_SIZE; ++row) {
        for (int col = 0; col < MATRIX_SIZE; ++col) {
            int result = 0;
            for (int k = 0; k < MATRIX_SIZE; ++k) {
                // Mapping 2D index (row, col) to 1D index
                int index_A = row * MATRIX_SIZE + k;
                int index_B = k * MATRIX_SIZE + col;
                result += bo_A_map[index_A] * bo_B_map[index_B];
            }
            bufReference[row * MATRIX_SIZE + col] = result;
        }
    }

    // Synchronize buffer content with device side
    std::cout << "Synchronize input buffer data to device global memory\n";
    bo_A.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    bo_B.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    std::cout << "Execution of the kernel\n";
    // Kernel arguments are (buffer_A, buffer_B, buffer_C, matrix_dimension)
    // Ensure this signature matches your kernel's definition.
    auto run = krnl(bo_A, bo_B, bo_C, MATRIX_SIZE);
    run.wait();

    // Get the output
    std::cout << "Get the output data from the device" << std::endl;
    bo_C.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

    // Validate our results
    std::cout << "Validating results...\n";
    if (std::memcmp(bo_C_map, bufReference.data(), matrix_size_bytes)) {
        throw std::runtime_error("Value read back does not match reference");
    }

    std::cout << "TEST PASSED\n";
    return 0;
}