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
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"
#include "correlation_impl.cuh"


#define CUDA_NUM_THREADS 1024
#define THREADS_PER_BLOCK 32
#define FULL_MASK 0xffffffff

template<typename T>
__global__ void correlationInitKernel(size_t size_init, T *input) {
  for (int thread_idx = blockIdx.x * blockDim.x + threadIdx.x; thread_idx < size_init;
       thread_idx += blockDim.x * gridDim.x) {
    input[thread_idx] = static_cast<T>(.0);
  }
}


template<typename T>
__forceinline__ __device__ T warpReduceSum(T val) {
        for (int offset = 16; offset > 0; offset /= 2)
                val += __shfl_down_sync(FULL_MASK, val, offset);
        return val;
}


template<typename T>
__forceinline__ __device__ T blockReduceSum(T val) {

        static __shared__ T shared[32];
        int lane = threadIdx.x % warpSize;
        int wid = threadIdx.x / warpSize;
        val = warpReduceSum(val);
        if (lane == 0)
                shared[wid] = val;

        __syncthreads();

        val = (threadIdx.x < blockDim.x / warpSize) ? shared[lane] : 0;


        if (wid == 0)
                val = warpReduceSum(val);
        return val;
}

template<typename T>
__global__ void NCHW2NHWAndpad_kernel(const T* input, T* padded_input,const int channels,const int height,const int width,const int pad_size){
    // n (batch size), c (num of channels), y (height), x (width)
    int n = blockIdx.x;
    int y = blockIdx.y;
    int x = blockIdx.z;

    int ch_off = threadIdx.x;
    //T value;

    int dimcyx = channels * height * width;
    int dimyx = height * width;

    int p_dimx = (width + 2 * pad_size);
    int p_dimy = (height + 2 * pad_size);
    int p_dimyxc = channels * p_dimy * p_dimx;
    int p_dimxc = p_dimx * channels;

    for (int c = ch_off; c < channels; c += THREADS_PER_BLOCK) {
      T value = input[n * dimcyx + c * dimyx + y * width + x];
      padded_input[n * p_dimyxc + (y + pad_size) * p_dimxc + (x + pad_size) * channels + c] = value;
    }

}

template <typename T>
void NCHW2NHWAndpad(T* input, T* padded_input, int batchSize, int channels, int height, int width, int pad_size, cudaStream_t stream){
   dim3 blocks_grid(batchSize, height, width);
   dim3 threads_block(THREADS_PER_BLOCK);
   int padded_size = batchSize * (height+2*pad_size) * (width+2*pad_size) *channels;
   correlationInitKernel<<<GET_BLOCKS(padded_size), GET_THREADS, 0, stream>>>(padded_size, padded_input);
   
   NCHW2NHWAndpad_kernel<T><<<blocks_grid, threads_block, 0, stream>>>
                        (input,padded_input,channels,height,width,pad_size);
}


template<typename T>
__global__ void correlation_forward(T*  output, const int nOutputChannels, const int outputHeight, const int outputWidth, 
                const T* rInput1, const T* rInput2, const int nInputChannels, const int pInputHeight, const int pInputWidth,
                const int kernel_size, const int max_displacement, const int stride1, const int stride2) 
{
        int32_t kernel_rad = (kernel_size - 1) / 2;

        int32_t displacement_rad = max_displacement / stride2;

        int32_t displacement_size = 2 * displacement_rad + 1;

        int32_t n = blockIdx.x;
        int32_t y1 = blockIdx.y * stride1 + max_displacement;
        int32_t x1 = blockIdx.z * stride1 + max_displacement;

        int32_t c = threadIdx.x;

        int32_t pdimyxc = pInputHeight * pInputWidth * nInputChannels;

        int32_t pdimxc = pInputWidth * nInputChannels;

        int32_t pdimc = nInputChannels;

        int32_t tdimcyx = nOutputChannels * outputHeight * outputWidth;
        int32_t tdimyx = outputHeight * outputWidth;
        int32_t tdimx = outputWidth;

        int32_t nelems = kernel_size * kernel_size * pdimc;

        // element-wise product along channel axis
        for (int tj = -displacement_rad; tj <= displacement_rad; ++tj) {
                for (int ti = -displacement_rad; ti <= displacement_rad; ++ti) {          
                        int x2 = x1 + ti * stride2;
                        int y2 = y1 + tj * stride2;

                        float acc0 = 0.0f;

                        for (int j = -kernel_rad; j <= kernel_rad; ++j) {
                                for (int i = -kernel_rad; i <= kernel_rad; ++i) {
                                        // THREADS_PER_BLOCK
                                        #pragma unroll
                                        for (int ch = c; ch < pdimc; ch += blockDim.x) {
                                                
                                                int indx1 = n * pdimyxc + (y1 + j) * pdimxc
                                                                + (x1 + i) * pdimc + ch;
                                                int indx2 = n * pdimyxc + (y2 + j) * pdimxc
                                                                + (x2 + i) * pdimc + ch;
                                                acc0 += static_cast<float>(rInput1[indx1] * rInput2[indx2]);
                                        }
                                }
                        }

                        if (blockDim.x == warpSize) {
                            __syncwarp();
                            acc0 = warpReduceSum(acc0);
                        } else {
                            __syncthreads();
                            acc0 = blockReduceSum(acc0);
                        }

                        if (threadIdx.x == 0) {

                                int tc = (tj + displacement_rad) * displacement_size
                                                + (ti + displacement_rad);
                                const int tindx = n * tdimcyx + tc * tdimyx + blockIdx.y * tdimx
                                                + blockIdx.z;
                                output[tindx] = static_cast<T>(acc0 / nelems);
                        }
            }
        }

}


template<typename T>
void correlation( T *output,int ob,int oc,int oh,int ow, int ic,int ih,int iw,
                 T *x1,T *x2,int kernel_size, int max_displacement,
                 int stride1,int stride2,cudaStream_t stream)
{

   int batchSize = ob;

   int nInputChannels = ic;
   int inputWidth = iw;
   int inputHeight = ih;

   int nOutputChannels = oc;
   int outputWidth = ow;
   int outputHeight = oh;

   dim3 threadsPerBlock(THREADS_PER_BLOCK);
   dim3 totalBlocksCorr(batchSize, outputHeight, outputWidth);

   int output_size = ob*oc*ow*oh;
   correlationInitKernel<<<GET_BLOCKS(output_size), GET_THREADS, 0, stream>>>(output_size, output);
   
   correlation_forward<T><<<totalBlocksCorr, threadsPerBlock, 0, stream>>>
                        (output, nOutputChannels, outputHeight, outputWidth,
                         x1,x2, nInputChannels, inputHeight, inputWidth,
                         kernel_size,
                         max_displacement,
                         stride1,
                         stride2);
}

template <typename T>
__global__ void correlation_backward_input1(int item, T *gradInput1, int nInputChannels, int inputHeight, int inputWidth,
                                            const T *gradOutput, int nOutputChannels, int outputHeight, int outputWidth,
                                            const T *rInput2,
                                            int pad_size,
                                            int kernel_size,
                                            int max_displacement,
                                            int stride1,
                                            int stride2)
  {
    // n (batch size), c (num of channels), y (height), x (width)

    int n = item;
    int y = blockIdx.x * stride1 + pad_size;
    int x = blockIdx.y * stride1 + pad_size;
    int c = blockIdx.z;
    int tch_off = threadIdx.x;

    int kernel_rad = (kernel_size - 1) / 2;
    int displacement_rad = max_displacement / stride2;
    int displacement_size = 2 * displacement_rad + 1;

    //
      int xmin = (x - kernel_rad - max_displacement) / stride1;
      int ymin = (y - kernel_rad - max_displacement) / stride1;
      int xmax = (x + kernel_rad - max_displacement) / stride1;
      int ymax = (y + kernel_rad - max_displacement) / stride1;

      if (xmax < 0 || ymax < 0 || xmin >= outputWidth || ymin >= outputHeight) {
          // assumes gradInput1 is pre-allocated and zero filled
        return;
      }

      if (xmin > xmax || ymin > ymax) {
          // assumes gradInput1 is pre-allocated and zero filled
        return;
      }

      xmin = max(0,xmin);
      xmax = min(outputWidth-1,xmax);

      ymin = max(0,ymin);
      ymax = min(outputHeight-1,ymax);
      //

    int pInputWidth = inputWidth + 2 * pad_size;
    int pInputHeight = inputHeight + 2 * pad_size;

    int pdimyxc = pInputHeight * pInputWidth * nInputChannels;
    int pdimxc = pInputWidth * nInputChannels;
    int pdimc = nInputChannels;

    int tdimcyx = nOutputChannels * outputHeight * outputWidth;
    int tdimyx = outputHeight * outputWidth;
    int tdimx = outputWidth;

    int odimcyx = nInputChannels * inputHeight* inputWidth;
    int odimyx = inputHeight * inputWidth;
    int odimx = inputWidth;

    T nelems = kernel_size * kernel_size * nInputChannels;

    __shared__ T prod_sum[THREADS_PER_BLOCK];
    prod_sum[tch_off] = 0;

    for (int tc = tch_off; tc < nOutputChannels; tc += THREADS_PER_BLOCK) {

      int i2 = (tc % displacement_size - displacement_rad) * stride2;
      int j2 = (tc / displacement_size - displacement_rad) * stride2;
      

      int indx2 = n * pdimyxc + (y + j2)* pdimxc + (x + i2) * pdimc + c;

      T val2 = rInput2[indx2];

      for (int j = ymin; j <= ymax; ++j) {
        for (int i = xmin; i <= xmax; ++i) {
          int tindx = n * tdimcyx + tc * tdimyx + j * tdimx + i;
          prod_sum[tch_off] += gradOutput[tindx] * val2;
        }
      }
    }
    __syncthreads();

    if(tch_off == 0) {
      T reduce_sum = 0;
      for(int idx = 0; idx < THREADS_PER_BLOCK; idx++) {
          reduce_sum += prod_sum[idx];
      }
      const int indx1 = n * odimcyx + c * odimyx + (y - pad_size) * odimx + (x - pad_size);
      gradInput1[indx1] = reduce_sum / nelems;

    }

}

template <typename T>
__global__ void correlation_backward_input2(int item, T  *gradInput2, int nInputChannels, int inputHeight, int inputWidth,
                                            const T *gradOutput, int nOutputChannels, int outputHeight, int outputWidth,
                                            const T *rInput1,
                                            int pad_size,
                                            int kernel_size,
                                            int max_displacement,
                                            int stride1,
                                            int stride2)
{
    // n (batch size), c (num of channels), y (height), x (width)

    int n = item;
    int y = blockIdx.x * stride1 + pad_size;
    int x = blockIdx.y * stride1 + pad_size;
    int c = blockIdx.z;

    int tch_off = threadIdx.x;

    int kernel_rad = (kernel_size - 1) / 2;
    int displacement_rad = max_displacement / stride2;
    int displacement_size = 2 * displacement_rad + 1;

    int pInputWidth = inputWidth + 2 * pad_size;
    int pInputHeight = inputHeight + 2 * pad_size;

    int pdimyxc = pInputHeight * pInputWidth * nInputChannels;
    int pdimxc = pInputWidth * nInputChannels;
    int pdimc = nInputChannels;

    int tdimcyx = nOutputChannels * outputHeight * outputWidth;
    int tdimyx = outputHeight * outputWidth;
    int tdimx = outputWidth;

    int odimcyx = nInputChannels * inputHeight* inputWidth;
    int odimyx = inputHeight * inputWidth;
    int odimx = inputWidth;

    T nelems = kernel_size * kernel_size * nInputChannels;
    __shared__ T prod_sum[THREADS_PER_BLOCK];
    prod_sum[tch_off] = 0;

    for (int tc = tch_off; tc < nOutputChannels; tc += THREADS_PER_BLOCK) {
      int i2 = (tc % displacement_size - displacement_rad) * stride2;
      int j2 = (tc / displacement_size - displacement_rad) * stride2;

      int xmin = (x - kernel_rad - max_displacement - i2) / stride1;
      int ymin = (y - kernel_rad - max_displacement - j2) / stride1;

      int xmax = (x + kernel_rad - max_displacement - i2) / stride1;
      int ymax = (y + kernel_rad - max_displacement - j2) / stride1;

      if (xmax < 0 || ymax < 0 || xmin >= outputWidth || ymin >= outputHeight) {
          // assumes gradInput2 is pre-allocated and zero filled
        continue;
      }

      if (xmin > xmax || ymin > ymax) {
          // assumes gradInput2 is pre-allocated and zero filled
          continue;
      }

      xmin = max(0,xmin);
      xmax = min(outputWidth-1,xmax);

      ymin = max(0,ymin);
      ymax = min(outputHeight-1,ymax);

      int indx1 = n * pdimyxc + (y - j2)* pdimxc + (x - i2) * pdimc + c;
      T val1 = rInput1[indx1];
      for (int j = ymin; j <= ymax; ++j) {
        for (int i = xmin; i <= xmax; ++i) {
          int tindx = n * tdimcyx + tc * tdimyx + j * tdimx + i;
          prod_sum[tch_off] += gradOutput[tindx] * val1;
        }
      }
    }

    __syncthreads();

    if(tch_off == 0) {
      T reduce_sum = 0;
      for(int idx = 0; idx < THREADS_PER_BLOCK; idx++) {
          reduce_sum += prod_sum[idx];
      }
      const int indx2 = n * odimcyx + c * odimyx + (y - pad_size) * odimx + (x - pad_size);
      gradInput2[indx2] = reduce_sum / nelems;
    }

}


template <typename T>
void correlationGrad(T *gradOutput,int gob, int goc, int goh, int gow,
                    T *input1, T *input2, int ic, int ih, int iw, T *gradInput1, T *gradInput2,
                    int pad_size, int kernel_size, int max_displacement, int stride1, int stride2, cudaStream_t stream)
  {

    int batchSize = gob;

    int nInputChannels = ic;
    int inputWidth = iw - 2* pad_size;
    int inputHeight = ih - 2* pad_size;

    int nOutputChannels = goc;
    int outputWidth = gow;
    int outputHeight = goh;
   
    dim3 threadsPerBlock(THREADS_PER_BLOCK);
    dim3 totalBlocksCorr(inputHeight, inputWidth, nInputChannels);

    int gradInput1_size = gob*nInputChannels*inputHeight*inputWidth;
    correlationInitKernel<<<GET_BLOCKS(gradInput1_size), GET_THREADS, 0, stream>>>(gradInput1_size, gradInput1);
    for (int n = 0; n < batchSize; ++n) {
      correlation_backward_input1<T><<<totalBlocksCorr, threadsPerBlock, 0, stream>>> (
              n, gradInput1, nInputChannels, inputHeight, inputWidth,
              gradOutput, nOutputChannels, outputHeight, outputWidth,
              input2,
              pad_size,
              kernel_size,
              max_displacement,
              stride1,
              stride2);

    }

    int gradInput2_size = gob*nInputChannels*inputHeight*inputWidth;
    correlationInitKernel<<<GET_BLOCKS(gradInput2_size), GET_THREADS, 0, stream>>>(gradInput2_size, gradInput2);
    for(int n = 0; n < batchSize; n++) {
      correlation_backward_input2<T><<<totalBlocksCorr, threadsPerBlock, 0, stream>>>(
            n, gradInput2, nInputChannels, inputHeight, inputWidth,
            gradOutput, nOutputChannels, outputHeight, outputWidth,
            input1,
            pad_size,
            kernel_size,
            max_displacement,
            stride1,
            stride2);
    }
}




template void correlation<float>( float *output,int ob,int oc,int oh,int ow, int ic,int ih,int iw,
                 float *x1,float *x2,int kernel_size, int max_displacement,
                 int stride1,int stride2,cudaStream_t stream);

template void correlation<half>( half *output,int ob,int oc,int oh,int ow, int ic,int ih,int iw,
                 half *x1,half *x2,int kernel_size, int max_displacement,
                 int stride1,int stride2,cudaStream_t stream);

template void correlationGrad<float>(float *gradOutput,int gob, int goc, int goh, int gow,
                    float *input1, float *input2, int ic, int ih, int iw,
                    float *gradInput1, float *gradInput2, 
                    int pad_size, int kernel_size, int max_displacement, int stride1, int stride2, cudaStream_t stream);

template void correlationGrad<half>(half *gradOutput,int gob, int goc, int goh, int gow,
                    half *input1, half *input2, int ic, int ih, int iw,
                    half *gradInput1, half *gradInput2, 
                    int pad_size, int kernel_size, int max_displacement, int stride1, int stride2, cudaStream_t stream);

template void NCHW2NHWAndpad<float>(float* input, float* output,int batchSize, int channels, int height, int width, int pad_size, cudaStream_t stream);

template void NCHW2NHWAndpad<half>(half* input, half* output, int batchSize, int channels, int height, int width, int pad_size, cudaStream_t stream);
