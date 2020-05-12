#include "adamax_impl.cuh"
#include <cuda_fp16.h>
template <typename T>
__global__ void AdamaxUpdateVariableKernel(const size_t size, T *variable, T *accumulation1, T *accumulation2,  T *learning_rate,  T *beta1,
                                              T *beta2,  T *gradient,  T *step) {                                    
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < (size); i += blockDim.x * gridDim.x) {
    const T tmp = 1.0;
    accumulation1[i] = beta1[0] * accumulation1[i] + (tmp - beta1[0]) * gradient[i];
    const T tmp2 = beta2[0] * accumulation2[i];
    if(tmp2 > fabsf(gradient[i])){
      accumulation2[i] = tmp2;
    }else{
      accumulation2[i] = fabsf(gradient[i]);
    }
   
    variable[i] -= (learning_rate[0] / (tmp - powf(beta1[0], step[0]))) * accumulation1[i] / (accumulation2[i]+1.0e-6);
  }
  return;
}
template <typename T>       
void AdamaxUpdateVariable(const size_t size, T *variable, T *accumulation1, T *accumulation2,  T *learning_rate,  T *beta1,
                            T *beta2,  T *gradient,  T *step, cudaStream_t cuda_stream){
  AdamaxUpdateVariableKernel<<<GET_BLOCKS(size), GET_THREADS, 0, cuda_stream>>>(size, variable, accumulation1, accumulation2,
                                                                                  learning_rate, beta1, beta2, gradient, step);
  return;
}
template void AdamaxUpdateVariable<float>(const size_t size, float *variable, float *accumulation1, float *accumulation2,
                                           float *learning_rate,  float *beta1,  float *beta2,  float *gradient,
                                           float *step, cudaStream_t cuda_stream);
