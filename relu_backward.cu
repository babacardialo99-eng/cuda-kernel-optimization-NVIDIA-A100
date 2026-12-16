// ReLU backward: grad_input[i] = grad_output[i] if input[i] > 0, else 0
//
// This is the naive kernel from Project 1. It is correct, and this operation
// is limited by memory bandwidth, not arithmetic. Make it move bytes as fast
// as the GPU allows: you may change the kernel, add kernels and helper
// functions, and change how relu_backward launches them. Keep the signature
// of relu_backward: bindings.cpp and benchmark.py call it.
// :
// Rules: no PyTorch math (torch::where, torch::relu, at::threshold_backward, ...).

#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void relu_backward_kernel(const float *grad_output, const float *input, float *grad_input, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
       grad_input[idx] = input[idx] > 0.0f ? grad_output[idx] : 0.0f;
    }
 }
 __global__ void relu_backward_vec4_kernel(const float *grad_output, const float *input, float *grad_input, int size) {

    // Step 1: Process 4 elements per thread with float4.
    // Treat the arrays as arrays of float4:
    const float4*  myInput  = reinterpret_cast<const float4*>(input); // Original input
    const float4*  myGrad   = reinterpret_cast<const float4*>(grad_output); // Incoming gradients
          float4*  myOutput = reinterpret_cast<float4*>(grad_input); // Output gradients
    
    // total number of group:
    int total_grid_Of_4 = size / 4; 

   int idx = blockIdx.x * blockDim.x + threadIdx.x;
   int stride = gridDim.x * blockDim.x; // total number of threads launched in the grid.
   
   // Each thread processes one float4
   for (int i = idx; i < total_grid_Of_4; i += stride) {
   
   // Create local copies:
   float4 x = myInput[i]; // 
   float4 g = myGrad[i];  // The 4 incomming gradients:

    float4 result;
    // If x.x <= 0,return 0 else: copy the incoming gradient g.somthing

    result.x  = x.x <= 0.0f ? 0.0 : g.x;
    result.y  = x.y <= 0.0f ? 0.0 : g.y; 
    result.z  = x.z <= 0.0f ? 0.0 : g.z;
    result.w  = x.w <= 0.0f ? 0.0 : g.w;
    
    myOutput[i] = result; // write 4 result at once.
  }

    // step 4: Handle leftover elements:
    int leftover = size % 4;  // how many are left: 0–3
    if (idx < leftover) {
       int element = total_grid_Of_4 * 4 + idx; // which leftover element this thread takes
       grad_input[element] = input[element] <= 0.0 ? 0.0f : grad_output[element];
    }
 }
  
 torch::Tensor relu_backward(torch::Tensor grad_output, torch::Tensor input) {
   
    TORCH_CHECK(grad_output.is_cuda() && input.is_cuda(), "tensors must be on the GPU");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "tensors must be float32");

    const int size = input.numel();
    auto grad_output_contig = grad_output.contiguous();
    auto input_contig = input.contiguous();
    auto grad_input = torch::empty_like(input_contig); // gradient input

    // step A: get the 3 raw pointers: 
    const  float* g_ptr  = grad_output_contig.data_ptr<float>(); // incoming gradient pointers(read only,so const float*)
    const  float* in_ptr = input_contig.data_ptr<float>();       // original input (read only, so const float*).
    float* output_ptr       = grad_input.data_ptr<float>();         // (we write to it, so plain float*, no const).   
     
    // Step B: Alignment check:
    bool aligned = 
    reinterpret_cast<uintptr_t>(g_ptr) % 16 == 0   && 
    reinterpret_cast<uintptr_t>(in_ptr) % 16 == 0  &&
    reinterpret_cast<std::uintptr_t>(output_ptr) % 16 == 0;
   
    // declare the threads per blocks: 
    int threadsperblock = 256; 
    // declare the number of blocks: 
    int blocks = ( (size + threadsperblock * 4) - 1 ) / (threadsperblock * 4);
    
    if (aligned) {
        // lunch the kernel vectorization(optimized) ReLU kernal version
        relu_backward_vec4_kernel<<<blocks, threadsperblock>>> (
        g_ptr,
        in_ptr,
        output_ptr,
        size
       );
    } else {

        // Run the original ReLU kernel: 
        int original_blocks = ( (size + threadsperblock - 1) / threadsperblock); 
      
        relu_backward_kernel<<<original_blocks, threadsperblock>>> (
        g_ptr,
        in_ptr,
        output_ptr,
        size
    ); 
   
  }
   cudaDeviceSynchronize(); // CPU stop and wait until GPU has finished all its work.
    return grad_input; // Return the calculated gradients to PyTorch."grad_input" stores the calculated gradients.
}


  








