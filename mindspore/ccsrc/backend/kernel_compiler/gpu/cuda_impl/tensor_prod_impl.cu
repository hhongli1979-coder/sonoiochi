#include "backend/kernel_compiler/gpu/cuda_impl/tensor_prod_impl.cuh"

template <typename T>
__global__ void TensorProdKernel(const size_t f_num, const size_t b_num, const size_t a_num, const T* x, T* y) {
size_t s_x = blockIdx.x * blockDim.x + threadIdx.x;
size_t s_y = blockIdx.y * blockDim.y + threadIdx.y;
size_t s_z = blockIdx.z * blockDim.z + threadIdx.z;
size_t b_x = blockDim.x * gridDim.x;
size_t b_y = blockDim.y * gridDim.y;
size_t b_z = blockDim.z * gridDim.z;

for (size_t i = s_x; i < f_num; i += b_x) {
    for (size_t j = s_y; j< b_num; j += b_y){
        y[i*b_num+j] = 1;
        for (size_t k = s_z; k < a_num; k += b_z){
            size_t sub = i*a_num*b_num+k*b_num+j;
            y[i*b_num+j] *= x[sub];
            }
        }
    }
}

template <typename T>
void TensorProd(const size_t &f_num, const size_t &b_num, const size_t &a_num, const T* x, T* y, cudaStream_t stream){
size_t thread_per_block = 256;
size_t block_per_grid = (f_num + thread_per_block - 1 ) / thread_per_block;

TensorProdKernel<<<block_per_grid, thread_per_block, 0, stream>>>(f_num, b_num, a_num, x, y);
return;
}
template void TensorProd(const size_t &f_num, const size_t &b_num, const size_t &a_num, const float * x, float * y, cudaStream_t stream);
template void TensorProd(const size_t &f_num, const size_t &b_num, const size_t &a_num, const int32_t * x, int32_t * y, cudaStream_t stream);
template void TensorProd(const size_t &f_num, const size_t &b_num, const size_t &a_num, const int64_t * x, int64_t * y, cudaStream_t stream);
template void TensorProd(const size_t &f_num, const size_t &b_num, const size_t &a_num, const half * x, half * y, cudaStream_t stream);