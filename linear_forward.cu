// Linear forward: output[b, o] = sum_i input[b, i] * weight[o, i] + bias[o]
//
//   input  (batch_size,  input_size)   row-major
//   weight (output_size, input_size)   row-major, as in torch.nn.Linear
//   bias   (output_size)
//   output (batch_size, output_size)  row-major
//
// This is the naive kernel from Project 1. It is correct but slow. Make it as
// fast as you can: you may change the kernel, add kernels and helper
// functions, and change how linear_forward launches them. Keep the signature
// of linear_forward: bindings.cpp and benchmark.py call it.
//
// Rules: FP32 arithmetic on CUDA cores only. No cuBLAS, cuDNN, CUTLASS,
// tensor cores (wmma/mma), TF32, or PyTorch math (torch::matmul, at::addmm, ...).

#include <torch/extension.h>
#include <cuda_runtime.h>
#define TILESIZE 32
#define THREAD_WORK 8 // Number of output elements each thread computes (1D version, 8 was fastest).

// ---- 2D register tiling settings ----
#define BM 128   // rows (batch) per block
#define BN 128   // columns (outputs) per block
#define BK 8     // k-chunk loaded into shared memory per step
#define TM 8     // rows per thread
#define TN 8     // columns per thread
#define NUM_THREADS ((BM / TM) * (BN / TN))   // 16 x 16 = 256 threads per block
__global__ void linear_forward_kernel(const float *input, const float *weight, const float *bias,
                                     float *output, int batch_size, int input_size, int output_size) {

    int batch_idx = blockIdx.y;
    int out_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (batch_idx < batch_size && out_idx < output_size)  {
  
        float sum = bias[out_idx];
        for (int i = 0; i < input_size; i++)  {
        sum += input[batch_idx * input_size + i] * weight[out_idx * input_size + i];
        }
        output[batch_idx * output_size + out_idx] = sum;
    }
}
// run on the GPU (thousands of Copies) at once. 
__global__ void tiled_kernel(const float *input, const float *weight, const float *bias,
                             float *output, int batch_size, int input_size, int output_size) {
  
    int row = blockIdx.y * TILESIZE + threadIdx.y;
    int col = blockIdx.x * TILESIZE + threadIdx.x;
    float sum[THREAD_WORK] = {0.0f};

    // calculate the number of tiles: 
    int num_tiles  = (input_size + TILESIZE - 1) / TILESIZE;


    // declare the 2 shared memory array:  
    __shared__ float  input_tile[TILESIZE][TILESIZE];
    __shared__ float  weight_tile[TILESIZE][TILESIZE + 1];

   // Step 4: Iterate through the tiles: 
   for (int t = 0; t < num_tiles; t++ ) {
     
   int input_col  = t * TILESIZE + threadIdx.x;            // whish coloumns to load from the current tile.
   int weight_row = blockIdx.x   * TILESIZE + threadIdx.y; // whish row to load from the current tile .
    
    // load the input to the shared matrix: 
   #pragma unroll
for (int w = 0; w < THREAD_WORK; w++) {

    int local_row = threadIdx.y + w * blockDim.y;
    int global_row = row + w * blockDim.y;

    if (global_row < batch_size && input_col < input_size) {
        input_tile[local_row][threadIdx.x] =
            input[global_row * input_size + input_col];
    } else {
        input_tile[local_row][threadIdx.x] = 0.0f;
    }
 }
 
   // load the weight to the shared matrix:::: 
    // load the weight to the shared matrix:
   for (int w = 0; w < THREAD_WORK; w++) {

       int local_row  = threadIdx.y + w * blockDim.y;   // row inside the tile: 0..31
       int global_row = weight_row  + w * blockDim.y;   // row inside the full weight matrix

       if (global_row < output_size && input_col < input_size) {
           weight_tile[local_row][threadIdx.x] =
           weight[global_row * input_size + input_col];
       } else {
           weight_tile[local_row][threadIdx.x] = 0.0f;
       }
   }
    //  Prevent threads from reading shared memory before loading is complete.
     __syncthreads();
   

   // Perform the metrix multiplication: input tile * weight
   // Multiply and accumulate values from the current tile
      
      for (int k = 0; k < TILESIZE; k++) {

    float weight_value = weight_tile[threadIdx.x][k];

    for (int w = 0; w < THREAD_WORK; w++)  {
    int local_row = threadIdx.y + w * blockDim.y;
    sum[w] += input_tile[local_row][k] * weight_value;
    }
}
    // Prevent threads from overwriting shared memory before multiplication is complete.
    __syncthreads();
} 

    // Add bias and store the final result in global memory
    // Store four output elements per thread
    for (int w = 0; w < THREAD_WORK; w++) {
    int global_row = row + w * blockDim.y;

    if (global_row < batch_size && col < output_size) {
    output[global_row * output_size + col] = sum[w] + bias[col];
   }
 }
}
   


// 2D register tiled kernel: each thread computes a TM x TN (8 x 8) square of outputs.
// Per k-step a thread reads 8 input values + 8 weight values from shared memory into
// registers (a[] and b[]) and does 8 x 8 = 64 multiplies with them.
__global__ void __launch_bounds__(NUM_THREADS)
tiled_2d_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                const float* __restrict__ bias, float* __restrict__ output,
                int batch_size, int input_size, int output_size) {

    // Shared tiles are stored TRANSPOSED: [k][row] so the compute loop reads along a row.
    // +4 padding avoids bank conflicts when the tiles are written.
    __shared__ float input_tile[BK][BM + 4];
    __shared__ float weight_tile[BK][BN + 4];

    int tx  = threadIdx.x;                  // 0..15 -> which columns this thread owns
    int ty  = threadIdx.y;                  // 0..15 -> which rows this thread owns
    int tid = ty * blockDim.x + tx;         // 0..255, thread number inside the block

    int block_row = blockIdx.y * BM;        // first batch row of this block
    int block_col = blockIdx.x * BN;        // first output column of this block

    float sum[TM][TN];                      // 64 running totals, kept in registers
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++)
            sum[i][j] = 0.0f;

    float a[TM];                            // 8 input values  (registers)
    float b[TN];                            // 8 weight values (registers)

    // Walk along the input_size (k) dimension, BK = 8 columns at a time
    for (int t = 0; t < input_size; t += BK) {

        // ---- Load: each tile has 128 x 8 = 1024 values, 256 threads -> 4 values each ----
        #pragma unroll
        for (int l = 0; l < (BM * BK) / NUM_THREADS; l++) {
            int e  = tid + l * NUM_THREADS; // 0..1023
            int r  = e / BK;                // row inside the tile: 0..127
            int k  = e % BK;                // k inside the tile:   0..7
            int gk = t + k;                 // global k

            int g_row = block_row + r;      // global batch row
            input_tile[k][r] = (g_row < batch_size && gk < input_size)
                               ? input[g_row * input_size + gk] : 0.0f;

            int g_col = block_col + r;      // global output column (= weight row)
            weight_tile[k][r] = (g_col < output_size && gk < input_size)
                                ? weight[g_col * input_size + gk] : 0.0f;
        }
        __syncthreads();                    // tiles fully loaded

        // ---- Compute: for each k, 16 shared reads -> 64 multiplies ----
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            #pragma unroll
            for (int i = 0; i < TM; i++) a[i] = input_tile[k][ty + i * (BM / TM)];   // rows ty, ty+16, ...
            #pragma unroll
            for (int j = 0; j < TN; j++) b[j] = weight_tile[k][tx + j * (BN / TN)];  // cols tx, tx+16, ...
            #pragma unroll
            for (int i = 0; i < TM; i++)
                #pragma unroll
                for (int j = 0; j < TN; j++)
                    sum[i][j] += a[i] * b[j];
        }
        __syncthreads();                    // done reading before the next load overwrites
    }

    // ---- Store the 64 outputs (+ bias), with bounds checks ----
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        int g_row = block_row + ty + i * (BM / TM);
        if (g_row >= batch_size) continue;
        #pragma unroll
        for (int j = 0; j < TN; j++) {
            int g_col = block_col + tx + j * (BN / TN);
            if (g_col < output_size)
                output[g_row * output_size + g_col] = sum[i][j] + bias[g_col];
        }
    }
}

  // Wrapper kernel: Run on the CPU, once per call. 
  torch::Tensor linear_forward(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {

    TORCH_CHECK(input.is_cuda() && weight.is_cuda() && bias.is_cuda(), "tensors must be on the GPU");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "tensors must be float32");

    const int batch_size  = input.size(0);
    const int input_size  = input.size(1);
    const int output_size = weight.size(0);

    auto input_contig  =  input.contiguous();
    auto weight_contig = weight.contiguous();
    auto bias_contig   =   bias.contiguous();
    auto output = torch::empty({batch_size, output_size}, input.options());

    // ---- 1D register tiled version (55.7% of cuBLAS), kept as backup ----
    // dim3 threads_per_block(TILESIZE, TILESIZE / THREAD_WORK);
    // dim3 number_of_blocks ( (output_size + TILESIZE - 1) / TILESIZE,  // x: column
    // ( batch_size   + TILESIZE - 1) / TILESIZE   // y: row
    // );


    // tiled_kernel<<<number_of_blocks, threads_per_block>>>(
    // input_contig.data_ptr<float>(), weight_contig.data_ptr<float>(),
    // bias_contig.data_ptr<float>(), output.data_ptr<float>(),
    // batch_size, input_size, output_size);



    // ---- 2D register tiled version: block = 16 x 16 threads, each block computes 128 x 128 outputs ----
    dim3 threads_per_block_2d(BN / TN, BM / TM);                     // (16, 16) = 256 threads
    dim3 number_of_blocks_2d((output_size + BN - 1) / BN,            // x: column
                             (batch_size  + BM - 1) / BM);           // y: row

    tiled_2d_kernel<<<number_of_blocks_2d, threads_per_block_2d>>>(
        input_contig.data_ptr<float>(), weight_contig.data_ptr<float>(),
        bias_contig.data_ptr<float>(), output.data_ptr<float>(),
        batch_size, input_size, output_size);

    cudaDeviceSynchronize();
    return output;
   }



 



