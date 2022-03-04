/**
 * Copyright 2022 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <thrust/reduce.h>
#include <stdio.h>
#include <algorithm>
#include "correlation_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"

#define CUDA_NUM_THREADS 1024
#define THREADS_PER_BLOCK 32
#define FULL_MASK 0xffffffff

// __device__ int GET_IDX(const int batch , const int channels, const int height, const int width,
//                         const int batch_stride , const int channels_stride, const int height_stride) {
//      return batch*batch_stride+channels*channels_stride+height*height_stride+width;
// }

template<typename T>
__global__ void correlationInitKernel(size_t size_init, T *input) {
  for (int thread_idx = blockIdx.x * blockDim.x + threadIdx.x; thread_idx < size_init;
       thread_idx += blockDim.x * gridDim.x) {
    input[thread_idx] = static_cast<T>(.0);
  }
}


template<typename T>
__forceinline__ __device__ T warpReduceSum(T value) {
        for (int offset = 16; offset > 0; offset /= 2)
                value += __shfl_down_sync(FULL_MASK, value, offset);
        return value;
}


template<typename T>
__forceinline__ __device__ T blockReduceSum(T value) {
        static __shared__ T shared[32];
        int lane = threadIdx.x % warpSize;
        int windex = threadIdx.x / warpSize;
        value = warpReduceSum(value);
        if (lane == 0)
                shared[windex] = value;

        __syncthreads();

        value = (threadIdx.x < blockDim.x / warpSize) ? shared[lane] : 0;

        if (windex == 0)
                value = warpReduceSum(value);
        return value;
}

template<typename T>
__global__ void NCHW2NHWAndpad_kernel(const T* input, T* padded_input,
            const int channels, const int height, const int width, const int pad_size) {
    // n (batch size), c (num of channels), y (height), x (width)
    int n = blockIdx.x;
    int y = blockIdx.y;
    int x = blockIdx.z;

    int channel_off = threadIdx.x;

    int p_dim_x = (width + 2 * pad_size);
    int p_dim_y = (height + 2 * pad_size);
    int p_dim_yxc = channels * p_dim_y * p_dim_x;
    int p_dim_xc = p_dim_x * channels;

    int dim_cyx = channels * height * width;
    int dim_yx = height * width;

    for (int c = channel_off; c < channels; c += THREADS_PER_BLOCK) {
      T value = input[n * dim_cyx + c * dim_yx + y * width + x];
      padded_input[n * p_dim_yxc + (y + pad_size) * p_dim_xc + (x + pad_size) * channels + c] = value;
    }
}

template <typename T>
void NCHW2NHWAndpad(T* input, T* padded_input,
                int batchSize, int channels, int height, int width, int pad_size, cudaStream_t stream) {
    dim3 blocks_grid(batchSize, height, width);
    dim3 threads_block(THREADS_PER_BLOCK);
    int padded_size = batchSize * (height+2*pad_size) * (width+2*pad_size) *channels;
    correlationInitKernel<<<GET_BLOCKS(padded_size), GET_THREADS, 0, stream>>>(padded_size, padded_input);
    NCHW2NHWAndpad_kernel<T><<<blocks_grid, threads_block, 0, stream>>>
                        (input, padded_input, channels, height, width, pad_size);
}


template<typename T>
__global__ void correlation_forward(T*  output,
                const int tdim_cyx, const int tdim_yx, const int tdim_x,
                const T* padded_input1, const T* padded_input2,
                const int pdim_yxc, const int pdim_xc, const int pdim_c,
                const int kernel_size, const int max_displacement, const int stride1, const int stride2) {
        int32_t kernel_radius = (kernel_size - 1) / 2;
        int32_t displacement_radius = max_displacement / stride2;
        int32_t displacement_size = 2 * displacement_radius + 1;

        int32_t nums = kernel_size * kernel_size * pdim_c;

        int32_t n = blockIdx.x;
        int32_t y1 = blockIdx.y * stride1 + max_displacement;
        int32_t x1 = blockIdx.z * stride1 + max_displacement;
        int32_t c = threadIdx.x;

        // element-wise product along channel axis
        for (int t_j = -displacement_radius; t_j <= displacement_radius; ++t_j) {
                for (int t_i = -displacement_radius; t_i <= displacement_radius; ++t_i) {
                        int x2 = x1 + t_i * stride2;
                        int y2 = y1 + t_j * stride2;
                        float acc = 0.0f;
                        for (int j = -kernel_radius; j <= kernel_radius; ++j) {
                                for (int i = -kernel_radius; i <= kernel_radius; ++i) {
                                        // THREADS_PER_BLOCK
                                        #pragma unroll
                                        for (int ch = c; ch < pdim_c; ch += blockDim.x) {
                                                //int index1 = GET_IDX(n, y1 + j, x1 + i, ch,
                                                //                       pdim_yxc, pdim_xc, pdim_c);
                                                //int index2 = GET_IDX(n, y2 + j, x2 + i, ch,
                                                //                       pdim_yxc, pdim_xc, pdim_c);
                                                int index1 = n * pdim_yxc + (y1 + j) * pdim_xc + (x1 + i) * pdim_c + ch;
                                                int index2 = n * pdim_yxc + (y2 + j) * pdim_xc + (x2 + i) * pdim_c + ch;
                                                acc += static_cast<float>(padded_input1[index1] *
                                                                          padded_input2[index2]);
                                        }
                                }
                        }

                        if (blockDim.x == warpSize) {
                            __syncwarp();
                            acc = warpReduceSum(acc);
                        } else {
                            __syncthreads();
                            acc = blockReduceSum(acc);
                        }

                        if (threadIdx.x == 0) {
                                int tc = (t_j + displacement_radius) * displacement_size
                                                + (t_i + displacement_radius);
                                const int tindex = n * tdim_cyx + tc * tdim_yx + blockIdx.y * tdim_x + blockIdx.z;
                                //GET_IDX(n, tc, blockIdx.y, blockIdx.z, tdim_cyx, tdim_yx, tdim_x);
                                output[tindex] = static_cast<T>(acc / nums);
                        }
                }
        }
}


template<typename T>
void correlation(T *output, int batchSize, int outputChannels, int outputHeight, int outputWidth,
                 int inputChannels, int inputHeight, int inputWidth,
                 T *x1, T *x2, int kernel_size, int max_displacement,
                 int stride1, int stride2, cudaStream_t stream) {
    dim3 threadsPerBlock(THREADS_PER_BLOCK);
    dim3 totalBlocksCorr(batchSize, outputHeight, outputWidth);

    int output_size = batchSize*outputChannels*outputWidth*outputHeight;
    correlationInitKernel<<<GET_BLOCKS(output_size), GET_THREADS, 0, stream>>>(output_size, output);

    int32_t pdim_yxc = inputHeight * inputWidth * inputChannels;
    int32_t pdim_xc = inputWidth * inputChannels;
    int32_t pdim_c = inputChannels;

    int32_t tdim_cyx = outputChannels * outputHeight * outputWidth;
    int32_t tdim_yx = outputHeight * outputWidth;
    int32_t tdim_x = outputWidth;

    correlation_forward<T><<<totalBlocksCorr, threadsPerBlock, 0, stream>>>
                        (output, tdim_cyx, tdim_yx, tdim_x,
                         x1, x2, pdim_yxc, pdim_xc, pdim_c,
                         kernel_size, max_displacement, stride1, stride2);
}

template <typename T>
__global__ void correlation_backward_input1(int item, T *grad_input_1,
                                            const int p_dim_yxc, const int p_dim_xc, const int p_dim_c,
                                            const int o_dim_cyx, const int o_dim_yx, const int o_dim_x,
                                            const T *gradOutput, int outputChannels, int outputHeight, int outputWidth,
                                            const T *padded_input2, int pad_size, int kernel_size, int max_displacement,
                                            int stride1, int stride2, int kernel_radius, int displacement_radius,
                                            int displacement_size) {
    // n (batch size), c (num of channels), y (height), x (width)
    int n = item;
    int y = blockIdx.x * stride1 + pad_size;
    int x = blockIdx.y * stride1 + pad_size;
    int c = blockIdx.z;
    int tch_off = threadIdx.x;

    int t_dim_cyx = outputChannels * outputHeight * outputWidth;
    int t_dim_yx = outputHeight * outputWidth;
    int t_dim_x = outputWidth;

    int x_min = (x - kernel_radius - max_displacement) / stride1;
    int y_min = (y - kernel_radius - max_displacement) / stride1;
    int x_max = (x + kernel_radius - max_displacement) / stride1;
    int y_max = (y + kernel_radius - max_displacement) / stride1;

    // assumes grad_input_1 is pre-allocated and zero filled
    if (x_max < 0 || y_max < 0 || x_min >= outputWidth || y_min >= outputHeight
        || x_min > x_max || y_min > y_max) {
        return;
    }

    x_min = max(0, x_min);
    x_max = min(outputWidth-1, x_max);

    y_min = max(0, y_min);
    y_max = min(outputHeight-1, y_max);

    T nums = kernel_size * kernel_size * p_dim_c;

    __shared__ T temp_sum[THREADS_PER_BLOCK];
    temp_sum[tch_off] = 0;

    for (int tc = tch_off; tc < outputChannels; tc += THREADS_PER_BLOCK) {
      int i2 = (tc % displacement_size - displacement_radius) * stride2;
      int j2 = (tc / displacement_size - displacement_radius) * stride2;
      int index2 =  n * p_dim_yxc + (y + j2) * p_dim_xc + (x + i2) * p_dim_c + c;
      //GET_IDX(n, y + j2, x + i2, c, p_dim_yxc, p_dim_xc, p_dim_c);

      T val2 = padded_input2[index2];

      for (int j = y_min; j <= y_max; ++j) {
        for (int i = x_min; i <= x_max; ++i) {
          int t_index = n * t_dim_cyx + tc * t_dim_yx + j * t_dim_x + i;
          //GET_IDX(n, tc, j, i, t_dim_cyx, t_dim_yx, t_dim_x);
          temp_sum[tch_off] += gradOutput[t_index] * val2;
        }
      }
    }
    __syncthreads();

    if (tch_off == 0) {
      T reduce_sum = 0;
      for (int index = 0; index < THREADS_PER_BLOCK; index++) {
          reduce_sum += temp_sum[index];
      }
      const int index1 = n * o_dim_cyx + c * o_dim_yx + (y - pad_size) * o_dim_x + (x - pad_size);
      //GET_IDX(n, c, y - pad_size, x - pad_size, o_dim_cyx, o_dim_yx, o_dim_x);
      grad_input_1[index1] = reduce_sum / nums;
    }
}

template <typename T>
__global__ void correlation_backward_input2(int item, T  *grad_input_2,
                                            const int p_dim_yxc, const int p_dim_xc, const int p_dim_c,
                                            const int o_dim_cyx, const int o_dim_yx, const int o_dim_x,
                                            const T *gradOutput, int outputChannels, int outputHeight, int outputWidth,
                                            const T *padded_input1, int pad_size, int kernel_size, int max_displacement,
                                            int stride1, int stride2, int kernel_radius, int displacement_radius,
                                            int displacement_size) {
    // n (batch size), c (num of channels), y (height), x (width)
    int n = item;
    int y = blockIdx.x * stride1 + pad_size;
    int x = blockIdx.y * stride1 + pad_size;
    int c = blockIdx.z;

    int tch_off = threadIdx.x;

    int t_dim_cyx = outputChannels * outputHeight * outputWidth;
    int t_dim_yx = outputHeight * outputWidth;
    int t_dim_x = outputWidth;


    __shared__ T prod_sum[THREADS_PER_BLOCK];
    prod_sum[tch_off] = 0;

    for (int tc = tch_off; tc < outputChannels; tc += THREADS_PER_BLOCK) {
      int i_2 = (tc % displacement_size - displacement_radius) * stride2;
      int j_2 = (tc / displacement_size - displacement_radius) * stride2;

      int x_min = (x - kernel_radius - max_displacement - i_2) / stride1;
      int y_min = (y - kernel_radius - max_displacement - j_2) / stride1;

      int x_max = (x + kernel_radius - max_displacement - i_2) / stride1;
      int y_max = (y + kernel_radius - max_displacement - j_2) / stride1;
      // assumes grad_input_2 is pre-allocated and zero filled
//       if (x_max < 0 || y_max < 0
//           || x_min >= outputWidth || y_min >= outputHeight
//           || x_min > x_max || y_min > y_max) {
//         continue;
//       }
      if(x_max >= 0 && y_max >= 0 && x_min < outputWidth && y_min <>=> outputHeight
        && x_min <= x_max && y_min <= y_max){
          x_min = max(0, x_min);
          x_max = min(outputWidth-1, x_max);

          y_min = max(0, y_min);
          y_max = min(outputHeight-1, y_max);
      }else{
        continue;
      }
      int index1 = n * p_dim_yxc + (y - j2) * p_dim_xc + (x - i2) * p_dim_c + c;
      T val1 = padded_input1[index1];
      for (int m = y_min; m <= y_max; ++m) {
         for (int n = x_min; n <= x_max; ++n) {
            int tindex = n * t_dim_cyx + tc * t_dim_yx + m * t_dim_x + n;
            prod_sum[tch_off] += gradOutput[tindex] * val1;
         }
      }
    }

    __syncthreads();


    if (tch_off == 0) {
      T reduce_sum = 0;
      for (int index = 0; index < THREADS_PER_BLOCK; index++) {
          reduce_sum += prod_sum[index];
      }
      const int index2 = n * o_dim_cyx + c * o_dim_yx + (y - pad_size) * o_dim_x + (x - pad_size);
      //GET_IDX(n, c, y - pad_size, x - pad_size, o_dim_cyx, o_dim_yx, o_dim_x);
      T nums = kernel_size * kernel_size * p_dim_c;
      grad_input_2[index2] = reduce_sum / nums;
    }
}

template <typename T>
void correlationGradInput1(T *gradOutput, int batchSize, int outputChannels, int outputHeight, int outputWidth,
                    T *gradInput1, T *padded_input2, int inputChannels, int p_inputHeight, int p_inputWidth,
                    int pad_size, int kernel_size, int max_displacement,
                    int stride1, int stride2, cudaStream_t stream) {

    int inputWidth = p_inputWidth - 2 * pad_size;
    int inputHeight = p_inputHeight - 2 * pad_size;

    dim3 threadsPerBlock(THREADS_PER_BLOCK);
    dim3 totalBlocksCorr(inputHeight, inputWidth, inputChannels);

    int gradInput1_size = batchSize*inputChannels*inputHeight*inputWidth;
    correlationInitKernel<<<GET_BLOCKS(gradInput1_size), GET_THREADS, 0, stream>>>(gradInput1_size, gradInput1);

    for (int n = 0; n < batchSize; ++n) {
      int p_dim_yxc = p_inputHeight * p_inputWidth * inputChannels;
      int p_dim_xc = p_inputWidth * inputChannels;
      int p_dim_c = inputChannels;

      int o_dim_cyx = inputChannels * inputHeight* inputWidth;
      int o_dim_yx = inputHeight * inputWidth;
      int o_dim_x = inputWidth;

      int kernel_radius = (kernel_size - 1) / 2;
      int displacement_radius = max_displacement / stride2;
      int displacement_size = 2 * displacement_radius + 1;

      correlation_backward_input1<T><<<totalBlocksCorr, threadsPerBlock, 0, stream>>> (
              n, gradInput1, p_dim_yxc, p_dim_xc, p_dim_c, o_dim_cyx, o_dim_yx, o_dim_x,
              gradOutput, outputChannels, outputHeight, outputWidth,
              padded_input2, pad_size, kernel_size, max_displacement, stride1, stride2,
              kernel_radius, displacement_radius, displacement_size);
    }
}

template <typename T>
void correlationGradInput2(T *gradOutput, int batchSize, int outputChannels, int outputHeight, int outputWidth,
                    T *gradInput2, T *padded_input1, int inputChannels, int p_inputHeight, int p_inputWidth,
                    int pad_size, int kernel_size, int max_displacement,
                    int stride1, int stride2, cudaStream_t stream) {

    int inputWidth = p_inputWidth - 2 * pad_size;
    int inputHeight = p_inputHeight - 2 * pad_size;

    dim3 threadsPerBlock(THREADS_PER_BLOCK);
    dim3 totalBlocksCorr(inputHeight, inputWidth, inputChannels);

    int gradInput2_size = batchSize*inputChannels*inputHeight*inputWidth;
    correlationInitKernel<<<GET_BLOCKS(gradInput2_size), GET_THREADS, 0, stream>>>(gradInput2_size, gradInput2);
    for (int n = 0; n < batchSize; n++) {
      int p_dim_yxc = p_inputHeight * p_inputWidth * inputChannels;
      int p_dim_xc = p_inputWidth * inputChannels;
      int p_dim_c = inputChannels;

      int o_dim_cyx = inputChannels * inputHeight* inputWidth;
      int o_dim_yx = inputHeight * inputWidth;
      int o_dim_x = inputWidth;

      int kernel_radius = (kernel_size - 1) / 2;
      int displacement_radius = max_displacement / stride2;
      int displacement_size = 2 * displacement_radius + 1;

      correlation_backward_input2<T><<<totalBlocksCorr, threadsPerBlock, 0, stream>>>(
            n, gradInput2, p_dim_yxc, p_dim_xc, p_dim_c, o_dim_cyx, o_dim_yx, o_dim_x,
            gradOutput, outputChannels, outputHeight, outputWidth,
            padded_input1, pad_size, kernel_size, max_displacement, stride1, stride2,
            kernel_radius, displacement_radius, displacement_size););
    }
}

/***
template <typename T>
void correlationGrad(T *gradOutput, int batchSize, int gradOutputChannels,
                    int outputHeight, int outputWidth,
                    T *padded_input1, T *padded_input2, int inputChannels, int p_inputHeight, int p_inputWidth,
                    T *gradInput1, T *gradInput2,
                    int pad_size, int kernel_size, int max_displacement,
                    int stride1, int stride2, cudaStream_t stream) {

    int inputWidth = p_inputWidth - 2 * pad_size;
    int inputHeight = p_inputHeight - 2 * pad_size;

    int p_dim_yxc = p_inputHeight * p_inputWidth * inputChannels;
    int p_dim_xc = p_inputWidth * inputChannels;
    int p_dim_c = inputChannels;

    int o_dim_cyx = inputChannels * inputHeight* inputWidth;
    int o_dim_yx = inputHeight * inputWidth;
    int o_dim_x = inputWidth;

    dim3 threadsPerBlock(THREADS_PER_BLOCK);
    dim3 totalBlocksCorr(inputHeight, inputWidth, inputChannels);

    int gradInput1_size = batchSize*inputChannels*inputHeight*inputWidth;
    correlationInitKernel<<<GET_BLOCKS(gradInput1_size), GET_THREADS, 0, stream>>>(gradInput1_size, gradInput1);

    for (int n = 0; n < batchSize; ++n) {
      correlation_backward_input1<T><<<totalBlocksCorr, threadsPerBlock, 0, stream>>> (
              n, gradInput1, p_dim_yxc, p_dim_xc, p_dim_c, o_dim_cyx, o_dim_yx, o_dim_x,
              gradOutput, gradOutputChannels, outputHeight, outputWidth,
              padded_input2, pad_size, kernel_size, max_displacement, stride1, stride2);
    }

    int gradInput2_size = batchSize*inputChannels*inputHeight*inputWidth;
    correlationInitKernel<<<GET_BLOCKS(gradInput2_size), GET_THREADS, 0, stream>>>(gradInput2_size, gradInput2);
    for (int n = 0; n < batchSize; n++) {
      correlation_backward_input2<T><<<totalBlocksCorr, threadsPerBlock, 0, stream>>>(
            n, gradInput2, p_dim_yxc, p_dim_xc, p_dim_c, o_dim_cyx, o_dim_yx, o_dim_x,
            gradOutput, gradOutputChannels, outputHeight, outputWidth,
            padded_input1, pad_size, kernel_size, max_displacement, stride1, stride2);
    }
}
***/

template void correlation<float>(float *output, int batchSize, int outputChannels, int outputHeight, int outputWidth,
                 int inputChannels, int inputHeight, int inputWidth,
                 float *x1, float *x2, int kernel_size, int max_displacement,
                 int stride1, int stride2, cudaStream_t stream);

template void correlation<half>(half *output, int batchSize, int outputChannels, int outputHeight, int outputWidth,
                 int inputChannels, int inputHeight, int inputWidth,
                 half *x1, half *x2, int kernel_size, int max_displacement,
                 int stride1, int stride2, cudaStream_t stream);

template void NCHW2NHWAndpad<float>(float* input, float* output, int batchSize, int channels, int height, int width,
                                    int pad_size, cudaStream_t stream);

template void NCHW2NHWAndpad<half>(half* input, half* output, int batchSize, int channels, int height, int width,
                                    int pad_size, cudaStream_t stream);

template void correlationGradInput1<float>(float *gradOutput, int batchSize, int outputChannels, int outputHeight, int outputWidth,
                    float *gradInput1, float *padded_input2, int inputChannels, int p_inputHeight, int p_inputWidth,
                    int pad_size, int kernel_size, int max_displacement,
                    int stride1, int stride2, cudaStream_t stream);

template void correlationGradInput1<half>(half *gradOutput, int batchSize, int outputChannels, int outputHeight, int outputWidth,
                    half *gradInput1, half *padded_input2, int inputChannels, int p_inputHeight, int p_inputWidth,
                    int pad_size, int kernel_size, int max_displacement,
                    int stride1, int stride2, cudaStream_t stream);

template void correlationGradInput2<float>(float *gradOutput, int batchSize, int outputChannels, int outputHeight, int outputWidth,
                    float *gradInput2, float *padded_input1, int inputChannels, int p_inputHeight, int p_inputWidth,
                    int pad_size, int kernel_size, int max_displacement,
                    int stride1, int stride2, cudaStream_t stream);

template void correlationGradInput2<half>(half *gradOutput, int batchSize, int outputChannels, int outputHeight, int outputWidth,
                    half *gradInput2, half *padded_input1, int inputChannels, int p_inputHeight, int p_inputWidth,
                    int pad_size, int kernel_size, int max_displacement,
                    int stride1, int stride2, cudaStream_t stream);

/***
template void correlationGrad<float>(float *gradOutput, int batchSize, int gradOutputChannels,
                    int outputHeight, int outputWidth,
                    float *input1, float *input2, int inputChannels, int pInputHeight, int pInputWidth,
                    float *gradInput1, float *gradInput2,
                    int pad_size, int kernel_size, int max_displacement, int stride1, int stride2, cudaStream_t stream);

template void correlationGrad<half>(half *gradOutput, int batchSize, int gradOutputChannels,
                    int outputHeight, int outputWidth,
                    half *input1, half *input2, int inputChannels, int pInputHeight, int pInputWidth,
                    half *gradInput1, half *gradInput2,
                    int pad_size, int kernel_size, int max_displacement, int stride1, int stride2, cudaStream_t stream);
**/