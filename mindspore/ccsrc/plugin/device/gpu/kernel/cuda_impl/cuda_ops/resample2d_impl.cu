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
#define CUDA_NUM_THREADS 512
#define THREADS_PER_BLOCK 64

#include <algorithm>
#include "resample2d_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"


template <typename T>
__global__ void Resample2dInitKernel(size_t size_init, T *input) {
  for (int thread_idx = blockIdx.x * blockDim.x + threadIdx.x; thread_idx < size_init;
       thread_idx += blockDim.x * gridDim.x) {
    input[thread_idx] = static_cast<T>(.0);
  }
}


__device__ int GET_INDEX(const int batch , const int channels, const int height, const int width,
                        const int batch_stride , const int channels_stride, const int height_stride) {
     return batch*batch_stride+channels*channels_stride+height*height_stride+width;
}

template <typename T>
__device__ T DIM3_INDEX(const T *input, const int batch , const int channels, const int height, const int width,
                        const int batch_stride , const int channels_stride, const int height_stride) {
    return input[batch*batch_stride+channels*channels_stride+height*height_stride+width];
}


template <typename T>
__global__ void Resample2dKernel(size_t size, const T *input1, const T *input2, T *out_data,
                    int batch_stride_x1, int channel_stride_x1, int height_stride_x1,
                    int batch_stride_x2, int channel_stride_x2, int height_stride_x2,
                    int batch_output, int channel_output, int height_output, int width_output,
                    int kernel_size, bool bilinear) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= size) {
        return;
    }

    float val = 0.0;

    int dim_b = batch_output;
    int dim_c = channel_output;
    int dim_h = height_output;
    int dim_w = width_output;
    int dim_chw = dim_c * dim_h * dim_w;
    int dim_hw  = dim_h * dim_w;
    int b = (index / dim_chw) % dim_b;
    int c = (index / dim_hw) % dim_c;
    int y = (index / dim_w) % dim_h;
    int x = (index) % dim_w;

    T dx = DIM3_INDEX(input2, b, 0, y, x, batch_stride_x2, channel_stride_x2, height_stride_x2);
    T dy = DIM3_INDEX(input2, b, 1, y, x, batch_stride_x2, channel_stride_x2, height_stride_x2);

    float xf = x + static_cast<float>(dx);
    float yf = y + static_cast<float>(dy);  // img+flow
    float alpha = xf - (floor(xf));  // alpha
    float beta = yf - (floor(yf));  // beta
    if (bilinear) {
        int xL = max(min(static_cast<int>(floor(xf)),    dim_w-1), 0);
        int xR = max(min(static_cast<int>(floor(xf)+1), dim_w -1), 0);
        int yT = max(min(static_cast<int>(floor(yf)),    dim_h-1), 0);
        int yB = max(min(static_cast<int>(floor(yf)+1),  dim_h-1), 0);
        for (int fy = 0; fy < kernel_size; fy += 1) {
            for (int fx = 0; fx < kernel_size; fx += 1) {
                T offTL = DIM3_INDEX(input1, b, c, yT + fy, xL + fx,
                                    batch_stride_x1, channel_stride_x1, height_stride_x1);
                T offTR = DIM3_INDEX(input1, b, c, yT + fy, xR + fx,
                                    batch_stride_x1, channel_stride_x1, height_stride_x1);
                T offBL = DIM3_INDEX(input1, b, c, yB + fy, xL + fx,
                                    batch_stride_x1, channel_stride_x1, height_stride_x1);
                T offBR = DIM3_INDEX(input1, b, c, yB + fy, xR + fx,
                                    batch_stride_x1, channel_stride_x1, height_stride_x1);
                val += (1. - alpha)*(1. - beta) *  static_cast<float>(offTL);
                val += (alpha)*(1. - beta) * static_cast<float>(offTR);
                val += (1. - alpha)*(beta) * static_cast<float>(offBL);
                val += (alpha)*(beta) * static_cast<float>(offBR);
            }
        }
        out_data[index] = static_cast<T>(val);
    } else {
        int xN = max(min(static_cast<int>(floor(xf + 0.5)), dim_w - 1), 0);
        int yN = max(min(static_cast<int>(floor(yf + 0.5)), dim_h - 1), 0);
        out_data[index] = DIM3_INDEX(input1, b, c, yN, xN, batch_stride_x1, channel_stride_x1, height_stride_x1);
    }
}



template <typename T>
void Resample2d(const T *x1, const T *x2 , T *out_data, int batch_x1, int channel_x1, int height_x1, int width_x1,
                    int batch_x2, int channel_x2, int height_x2, int width_x2 ,
                    int batch_output, int channel_output, int height_output, int width_output,
                int kernel_size, bool bilinear, cudaStream_t cuda_stream) {
    int batch_stride_x1  = channel_x1 * height_x1 * width_x1;
    int channel_stride_x1  = height_x1 * width_x1;
    int height_stride_x1 = width_x1;
    int batch_stride_x2 = channel_x2 * height_x2 * width_x2;
    int channel_stride_x2  = height_x2 * width_x2;
    int height_stride_x2  = width_x2;
    size_t size = batch_output * channel_output * height_output * width_output;
    Resample2dInitKernel<<<GET_BLOCKS(size), GET_THREADS, 0, cuda_stream>>>(size, out_data);

    Resample2dKernel<<< (size + CUDA_NUM_THREADS - 1)/CUDA_NUM_THREADS, CUDA_NUM_THREADS, 0, cuda_stream>>>
                   (size, x1, x2, out_data, batch_stride_x1, channel_stride_x1, height_stride_x1,
                   batch_stride_x2, channel_stride_x2, height_stride_x2, batch_output, channel_output,
                    height_output, width_output, kernel_size , bilinear);
}



template <typename T>
__global__ void kernel_resample2d_grad_input1(size_t size,
    const T* input1, int batch_input1, int channel_input1, int height_input1, int width_input1,
    const T* input2, int batch_stride_input2, int channel_stride_input2, int height_stride_input2,
    const T* gradOutput, int batch_gradOutput, int channel_gradOutput, int height_gradOutput, int width_gradOutput,
    int batch_stride_gradOutput, int channel_stride_gradOutput, int height_stride_gradOutput,
    T* gradInput, int batch_stride_gradInput, int channel_stride_gradInput, int height_stride_gradInput,
    int kernel_size, bool bilinear) {

    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= size) {
        return;
    }

    int dim_b = batch_gradOutput;
    int dim_c = channel_gradOutput;
    int dim_h = height_gradOutput;
    int dim_w = width_gradOutput;
    int dim_chw = dim_c * dim_h * dim_w;
    int dim_hw  = dim_h * dim_w;

    int b = (index / dim_chw) % dim_b;
    int c = (index / dim_hw)  % dim_c;
    int y = (index / dim_w)   % dim_h;
    int x = (index)  % dim_w;

    T dx = DIM3_INDEX(input2, b, 0, y, x, batch_stride_input2, channel_stride_input2, height_stride_input2);
    T dy = DIM3_INDEX(input2, b, 1, y, x, batch_stride_input2, channel_stride_input2, height_stride_input2);

    T xf = static_cast<T>(x) + dx;
    T yf = static_cast<T>(y) + dy;
    T alpha = xf -  static_cast<T>(static_cast<int>(xf));  // alpha
    T beta = yf - static_cast<T>(static_cast<int>(yf));  // beta

    int idim_h = height_input1;
    int idim_w = width_input1;

    int xL = max(min(static_cast<int>(floor(static_cast<float>(xf))),    idim_w-1), 0);
    int xR = max(min(static_cast<int>(floor(static_cast<float>(xf))+1), idim_w -1), 0);
    int yT = max(min(static_cast<int>(floor(static_cast<float>(yf))),    idim_h-1), 0);
    int yB = max(min(static_cast<int>(floor(static_cast<float>(yf))+1),  idim_h-1), 0);

    T w1, w2, w3, w4;
    T num = static_cast<T>(1.f);
    w1 = (num-alpha)*(num-beta);
    w2 = (alpha)*(num-beta);
    w3 = (num-alpha)*(beta);
    w4 = (alpha)*(beta);

    T gradnum = DIM3_INDEX(gradOutput, b, c, y, x,
            batch_stride_gradOutput, channel_stride_gradOutput, height_stride_gradOutput);
    for (int fy = 0; fy < kernel_size; fy += 1) {
        for (int fx = 0; fx < kernel_size; fx += 1) {
            int indexTL = GET_INDEX(b, c, (yT + fy), (xL + fx),
                        batch_stride_gradInput, channel_stride_gradInput, height_stride_gradInput);
            MsAtomicAdd(&gradInput[indexTL], w1 * gradnum);

            int indexTR = GET_INDEX(b, c, (yT + fy), (xR + fx),
                        batch_stride_gradInput, channel_stride_gradInput, height_stride_gradInput);
            MsAtomicAdd(&gradInput[indexTR], w2 * gradnum);

            int indexBL = GET_INDEX(b, c, (yB + fy), (xL + fx),
                        batch_stride_gradInput, channel_stride_gradInput, height_stride_gradInput);
            MsAtomicAdd(&gradInput[indexBL], w3 * gradnum);

            int indexBR = GET_INDEX(b, c, (yB + fy), (xR + fx),
                        batch_stride_gradInput, channel_stride_gradInput, height_stride_gradInput);
            MsAtomicAdd(&gradInput[indexBR], w4 * gradnum);
        }
    }
}


template <typename T>
__global__ void kernel_resample2d_grad_input2(size_t size,
    const T  *input1, int batch_stride_input1, int channel_stride_input1, int height_stride_input1,
    const T  *input2, int batch_stride_input2, int channel_stride_input2, int height_stride_input2,
    const T  *gradOutput, int channel_gradOutput, int batch_stride_gradOutput,
    int channel_stride_gradOutput, int height_stride_gradOutput,
    T  *gradInput, int batch_gradInput, int channel_gradInput, int height_gradInput, int width_gradInput,
    int batch_stride_gradInput, int channel_stride_gradInput, int height_stride_gradInput,
    int kernel_size, bool bilinear) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= size) {
        return;
    }

    float output = 0.0;
    int kernel_rad = (kernel_size - 1)/2;

    int dim_b = batch_gradInput;
    int dim_c = channel_gradInput;
    int dim_h = height_gradInput;
    int dim_w = width_gradInput;
    int dim_chw = dim_c * dim_h * dim_w;
    int dim_hw  = dim_h * dim_w;

    int b = (index / dim_chw) % dim_b;
    int c = (index / dim_hw)  % dim_c;
    int y = (index / dim_w)   % dim_h;
    int x = (index)  % dim_w;

    int odim_c = channel_gradOutput;

    T dx = DIM3_INDEX(input2, b, 0, y, x, batch_stride_input2, channel_stride_input2, height_stride_input2);
    T dy = DIM3_INDEX(input2, b, 1, y, x, batch_stride_input2, channel_stride_input2, height_stride_input2);

    float xf = static_cast<float>(x) + static_cast<float>(dx);
    float yf = static_cast<float>(y) + static_cast<float>(dy);

    int xL = max(min(static_cast<int>(floor(xf)),    dim_w-1), 0);
    int xR = max(min(static_cast<int>(floor(xf)+1), dim_w -1), 0);
    int yT = max(min(static_cast<int>(floor(yf)),    dim_h-1), 0);
    int yB = max(min(static_cast<int>(floor(yf)+1),  dim_h-1), 0);

    if (c % 2) {
        float gamma = 1 - (xf - floor(xf));  // alpha
        for (int i = 0; i <= 2*kernel_rad ; ++i) {
            for (int j = 0; j <= 2*kernel_rad; ++j) {
                for (int ch = 0; ch < odim_c; ++ch) {
                    float gradout = static_cast<float>(DIM3_INDEX(gradOutput, b, ch, y, x,
                     batch_stride_gradOutput, channel_stride_gradOutput, height_stride_gradOutput));
                    output += (gamma) * gradout * static_cast<float>(DIM3_INDEX(input1, b, ch, (yB + j), (xL + i),
                                batch_stride_input1, channel_stride_input1, height_stride_input1));
                    output -= (gamma) * gradout * static_cast<float>(DIM3_INDEX(input1, b, ch, (yT + j), (xL + i),
                                batch_stride_input1, channel_stride_input1, height_stride_input1));
                    output += (1-gamma) * gradout * static_cast<float>(DIM3_INDEX(input1, b, ch, (yB + j), (xR + i),
                                batch_stride_input1, channel_stride_input1, height_stride_input1));
                    output -= (1-gamma) * gradout * static_cast<float>(DIM3_INDEX(input1, b, ch, (yT + j), (xR + i),
                                batch_stride_input1, channel_stride_input1, height_stride_input1));
                }
            }
        }
    } else {
        float gamma = 1 - (yf - floor(yf));  // alpha
        for (int i = 0; i <= 2*kernel_rad; ++i) {
            for (int j = 0; j <= 2*kernel_rad; ++j) {
                for (int ch = 0; ch < odim_c; ++ch) {
                    float gradout = static_cast<float>(DIM3_INDEX(gradOutput, b, ch, y, x,
                                batch_stride_gradOutput, channel_stride_gradOutput, height_stride_gradOutput));
                    output += (gamma) * gradout * static_cast<float>(DIM3_INDEX(input1, b, ch, (yT + j), (xR + i),
                                batch_stride_input1, channel_stride_input1, height_stride_input1));
                    output -= (gamma)* gradout * static_cast<float>(DIM3_INDEX(input1, b, ch, (yT + j), (xL + i),
                                batch_stride_input1, channel_stride_input1, height_stride_input1));
                    output += (1-gamma)* gradout * static_cast<float>(DIM3_INDEX(input1, b, ch, (yB + j), (xR + i),
                                batch_stride_input1, channel_stride_input1, height_stride_input1));
                    output -= (1-gamma) * gradout * static_cast<float>(DIM3_INDEX(input1, b, ch, (yB + j), (xL + i),
                                batch_stride_input1, channel_stride_input1, height_stride_input1));
                }
            }
        }
    }
    gradInput[index] = static_cast<T>(output);
}


template <typename T>
void Resample2dGrad(const T *x1, const T *x2, T *dx1, T *dx2, const T *dout,
                    int batch_x1, int channel_x1, int height_x1, int width_x1,
                    int batch_x2, int channel_x2, int height_x2, int width_x2,
                    int batch_dout, int channel_dout, int height_dout, int width_dout,
                    int kernel_size, bool bilinear, cudaStream_t cuda_stream) {
    int batch_dx1  = batch_x1;
    int channel_dx1  = channel_x1;
    int height_dx1  = height_x1;
    int width_dx1 = width_x1;
    int batch_dx2  = batch_x2;
    int channel_dx2 = channel_x2;
    int height_dx2 = height_x2;
    int width_dx2 = width_x2;
    int batch_stride_x1  = channel_x1 * height_x1 * width_x1;
    int channel_stride_x1  = height_x1 * width_x1;
    int height_stride_x1  = width_x1;
    int width_stride_x1 = 1;
    int batch_stride_x2  = channel_x2 * height_x2 * width_x2;
    int channel_stride_x2  = height_x2 * width_x2;
    int height_stride_x2 = width_x2;
    int width_stride_x2 = 1;
    int batch_stride_dx1  = batch_stride_x1;
    int channel_stride_dx1 = channel_stride_x1;
    int height_stride_dx1 = height_stride_x1;
    int width_stride_dx1 = width_stride_x1;
    int batch_stride_dx2  = batch_stride_x2;
    int channel_stride_dx2 = channel_stride_x2;
    int height_stride_dx2 = height_stride_x2;
    int width_stride_dx2 = width_stride_x2;
    int batch_stride_dout  = channel_dout * height_dout * width_dout;
    int channel_stride_dout  = height_dout * width_dout;
    int height_stride_dout  = width_dout;
    int width_stride_dout  = 1;

    size_t dx1_size = batch_dx1 * channel_dx1 * height_dx1 * width_dx1;
    Resample2dInitKernel<<<GET_BLOCKS(dx1_size), GET_THREADS, 0, cuda_stream>>>(dx1_size, dx1);
    size_t dx2_size = batch_dx2 * channel_dx2 * height_dx2 * width_dx2;
    Resample2dInitKernel<<<GET_BLOCKS(dx2_size), GET_THREADS, 0, cuda_stream>>>(dx2_size, dx2);

    size_t dout_size = batch_dout * channel_dout * height_dout * width_dout;

    kernel_resample2d_grad_input1<T><<<(dout_size + CUDA_NUM_THREADS - 1)/CUDA_NUM_THREADS, CUDA_NUM_THREADS,
                                     0, cuda_stream>>>(dout_size,
                                     x1, batch_x1, channel_x1, height_x1, width_x1,
                                     x2, batch_stride_x2, channel_stride_x2, height_stride_x2,
                                     dout, batch_dout, channel_dout, height_dout, width_dout,
                                     batch_stride_dout, channel_stride_dout, height_stride_dout,
                                     dx1, batch_stride_dx1, channel_stride_dx1, height_stride_dx1,
                                     kernel_size, bilinear);

    kernel_resample2d_grad_input2<T><<<(dx2_size + CUDA_NUM_THREADS - 1)/CUDA_NUM_THREADS, CUDA_NUM_THREADS,
                                    0, cuda_stream>>>(dx2_size,
                                     x1, batch_stride_x1, channel_stride_x1, height_stride_x1,
                                     x2, batch_stride_x2, channel_stride_x2, height_stride_x2,
                                     dout, channel_dout, batch_stride_dout, channel_stride_dout, height_stride_dout,
                                     dx2, batch_dx2, channel_dx2, height_dx2, width_dx2,
                                     batch_stride_dx2, channel_stride_dx2, height_stride_dx2,
                                     kernel_size, bilinear);
}

template CUDA_LIB_EXPORT void Resample2d<float>(const float *x1, const float *x2, float *out_data,
                                                int batch_x1, int channel_x1, int height_x1, int width_x1,
                                                int batch_x2, int channel_x2, int height_x2, int width_x2,
                                                int batch_output, int channel_output, int height_output,
                                                int width_output, int kernel_size, bool bilinear,
                                                cudaStream_t cuda_stream);


template CUDA_LIB_EXPORT void Resample2d<half>(const half *x1, const half *x2, half *out_data,
                                               int batch_x1, int channel_x1, int height_x1, int width_x1,
                                               int batch_x2, int channel_x2, int height_x2, int width_x2,
                                               int batch_output, int channel_output, int height_output,
                                               int width_output, int kernel_size, bool bilinear,
                                               cudaStream_t cuda_stream);


template CUDA_LIB_EXPORT void Resample2dGrad<float>(const float *x1, const float *x2, float *dx1, float *dx2,
                                                    const float *dout, int batch_x1, int channel_x1, int height_x1,
                                                    int width_x1, int batch_x2, int channel_x2, int height_x2,
                                                    int width_x2, int batch_dout, int channel_dout, int height_dout,
                                                    int width_dout, int kernel_size, bool bilinear,
                                                    cudaStream_t cuda_stream);


template CUDA_LIB_EXPORT void Resample2dGrad<half>(const half *x1, const half *x2, half *dx1, half *dx2,
                                                   const half *dout, int batch_x1, int channel_x1, int height_x1,
                                                   int width_x1, int batch_x2, int channel_x2, int height_x2,
                                                   int width_x2, int batch_dout, int channel_dout, int height_dout,
                                                   int width_dout, int kernel_size, bool bilinear,
                                                   cudaStream_t cuda_stream);
