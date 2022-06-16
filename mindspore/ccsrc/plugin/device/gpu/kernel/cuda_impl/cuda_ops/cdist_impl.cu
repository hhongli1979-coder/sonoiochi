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
 * limitations under the License
 */

#include "cdist_impl.cuh"
#include <math.h>
#include <cmath>


//ZERO
template <typename T>
__device__ void CdistZeroNormalcompute(const T *input_x, const T *input_y, T *output, int64_t col, float p) {
  T result = 0;
  for (int64_t i = 0; i < col; i++) {
    double num_1 = static_cast<double>(input_x[i]);
    double num_2 = static_cast<double>(input_y[i]);
    auto x = std::abs(num_1-num_2);
    auto tmp = std::ceil(x);
    float result_d = static_cast<float>(tmp);
    result += std::min(std::ceil(result_d), 1.0f);
  }
  *output = result;
}

template <typename T>
__global__ void CdistZero(size_t out_size, T *input_x, T *input_y, T *output, T *out_temp,  int64_t x_row, int64_t y_row,
                          int64_t col, double p, int64_t batch) {
  int j=0;
  for (int64_t b_i = 0; b_i < batch; b_i++) {
    for (int64_t p_i = 0; p_i < x_row; p_i++) {
      auto in_data_tmp1 = input_y;
      for (int64_t r_i = 0; r_i < y_row; r_i++) {
        //printf("CdistZeroNormalcompute");
        CdistZeroNormalcompute<T>(input_x, in_data_tmp1, &(out_temp[r_i+p_i*y_row]), col, p);
        printf("--------j=%d-------out_temp[%d]:%lf",j,j,out_temp[j]);
        j++;
        in_data_tmp1 = in_data_tmp1 + col;
      }
      input_x = input_x + col;
    }
    input_y = input_y + y_row * col;
  }
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    printf("!!!!!!out_temp_pos[%d]:%lf\n",pos,out_temp[pos]);
    output[pos] = out_temp[pos];
  }
}


//ONE
template <typename T>
__device__ void CdistOneNormalcompute(const T *input_x, const T *input_y, T *output, int64_t col, float p) {
  T result = 0;
  for (int64_t i = 0; i < col; i++) {
    double num_1 = static_cast<double>(input_x[i]);
    //printf("num1:%lf",num_1);
    double num_2 = static_cast<double>(input_y[i]);
    //printf("num2:%lf",num_2);
    T x = std::abs(num_1-num_2);
    result += x;
    //printf("---num_1=%lf---num_2=%lf---x=%lf---result:%lf\n", num_1, num_2, x, result);
  }
  //printf("\n");
  *output = result;
}

template <typename T>
__global__ void CdistOne(size_t out_size, T *input_x, T *input_y, T *output, T *out_temp,  int64_t x_row, int64_t y_row,
                          int64_t col, double p, int64_t batch) {
  int j=0;
  for (int64_t b_i = 0; b_i < batch; b_i++) {
    for (int64_t p_i = 0; p_i < x_row; p_i++) {
      auto in_data_tmp1 = input_y;
      for (int64_t r_i = 0; r_i < y_row; r_i++) {
        CdistOneNormalcompute<T>(input_x, in_data_tmp1, &(out_temp[r_i+p_i*y_row]), col, p);
        printf("--------j=%d-------out_temp[%d]:%lf",j,j,out_temp[j]);
        j++;
        in_data_tmp1 = in_data_tmp1 + col;
      }
      input_x = input_x + col;
    }
    input_y = input_y + y_row * col;
  }
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    printf("!!!!!!out_temp_pos[%d]:%lf\n",pos,out_temp[pos]);
    output[pos] = out_temp[pos];
  }
}


//TWO
template <typename T>
__device__ void CdistTwoNormalcompute(const T *input_x, const T *input_y, T *output, int64_t col, float p) {
  T result = 0;
  for (int64_t i = 0; i < col; i++) {
    double num_1 = static_cast<double>(input_x[i]);
    double num_2 = static_cast<double>(input_y[i]);
    T x = std::abs(num_1-num_2);
    result += x * x;
  }
  double result_d = static_cast<double>(result);
  auto res = std::sqrt(result_d);
  *output = res;
}

template <typename T>
__global__ void CdistTwo(size_t out_size, T *input_x, T *input_y, T *output, T *out_temp,  int64_t x_row, int64_t y_row,
                          int64_t col, double p, int64_t batch) {
  int j=0;
  for (int64_t b_i = 0; b_i < batch; b_i++) {
    for (int64_t p_i = 0; p_i < x_row; p_i++) {
      auto in_data_tmp1 = input_y;
      for (int64_t r_i = 0; r_i < y_row; r_i++) {
        CdistTwoNormalcompute<T>(input_x, in_data_tmp1, &(out_temp[r_i+p_i*y_row]), col, p);
        printf("--------j=%d-------out_temp[%d]:%lf",j,j,out_temp[j]);
        j++;
        in_data_tmp1 = in_data_tmp1 + col;
      }
      input_x = input_x + col;
    }
    input_y = input_y + y_row * col;
  }
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    printf("!!!!!!out_temp_pos[%d]:%lf\n",pos,out_temp[pos]);
    output[pos] = out_temp[pos];
  }
}


//NORMAL
template <typename T>
__device__ void CdistPNormalcompute(const T *input_x, const T *input_y, T *output, int64_t col, float p) {
  T result = 0;
  for (int64_t i = 0; i < col; i++) {
    double num_1 = static_cast<double>(input_x[i]);
    double num_2 = static_cast<double>(input_y[i]);
    T x = std::abs(num_1-num_2);
    result += std::pow(x, p);
  }
  double result_d = static_cast<double>(result);
  *output = std::pow(result_d, 1.0 / p);
}

template <typename T>
__global__ void CdistP(size_t out_size, T *input_x, T *input_y, T *output, T *out_temp,  int64_t x_row, int64_t y_row,
                          int64_t col, double p, int64_t batch) {
  int j=0;
  for (int64_t b_i = 0; b_i < batch; b_i++) {
    for (int64_t p_i = 0; p_i < x_row; p_i++) {
      auto in_data_tmp1 = input_y;
      for (int64_t r_i = 0; r_i < y_row; r_i++) {
        CdistPNormalcompute<T>(input_x, in_data_tmp1, &(out_temp[r_i+p_i*y_row]), col, p);
        printf("--------j=%d-------out_temp[%d]:%lf",j,j,out_temp[j]);
        j++;
        in_data_tmp1 = in_data_tmp1 + col;
      }
      input_x = input_x + col;
    }
    input_y = input_y + y_row * col;
  }
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    printf("!!!!!!out_temp_pos[%d]:%lf\n",pos,out_temp[pos]);
    output[pos] = out_temp[pos];
  }
}


//INF
template <typename T>
__device__ void CdistInfNormalcompute(const T *input_x, const T *input_y, T *output, int64_t col, float p) {
  T result = 0;
  for (int64_t i = 0; i < col; i++) {
    double num_1 = static_cast<double>(input_x[i]);
    double num_2 = static_cast<double>(input_y[i]);
    T x = std::abs(num_1-num_2);
    result = std::max(result, x);
  }
  *output = result;
}

template <typename T>
__global__ void CdistInf(size_t out_size, T *input_x, T *input_y, T *output, T *out_temp, int64_t x_row, int64_t y_row,
                         int64_t col, double p, int64_t batch) {
  int j=0;
  for (int64_t b_i = 0; b_i < batch; b_i++) {
    for (int64_t p_i = 0; p_i < x_row; p_i++) {
      auto in_data_tmp1 = input_y;
      for (int64_t r_i = 0; r_i < y_row; r_i++) {
        CdistInfNormalcompute<T>(input_x, in_data_tmp1, &(out_temp[r_i+p_i*y_row]), col, p);
        printf("--------j=%d-------out_temp[%d]:%lf",j,j,out_temp[j]);
        j++;
        in_data_tmp1 = in_data_tmp1 + col;
      }
      input_x = input_x + col;
    }
    input_y = input_y + y_row * col;
  }
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    printf("!!!!!!out_temp_pos[%d]:%lf\n",pos,out_temp[pos]);
    output[pos] = out_temp[pos];
  }
}

bool checkinf(const double p)  {
  return (p >= INT_MAX || p <= -INT_MAX);
}


//CAL
template <typename T>
void CalCdist(size_t out_size, T *input_x, T *input_y, T *output, int64_t x_row, int64_t y_row, int64_t col, double p,
              int64_t batch, const uint32_t &device_id, cudaStream_t cuda_stream) {
  printf("T *out_temp;\n");
  T *out_temp;
  printf("cudaMalloc\n");
  cudaMalloc((void**) &out_temp, sizeof(T) * out_size);
  printf("memset\n");
  cudaMemset(out_temp, 0, out_size * sizeof(T));
  if (p == 0.0) {
    printf("CdistZero\n");
    CdistZero<T><<<CUDA_BLOCKS(device_id, out_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, input_x,
                                                                 input_y, output, out_temp, x_row, y_row, col, p, batch);
    printf("CdistZeroOver\n");
  }  else if (checkinf(p)) {
    printf("CdistInf\n");
    CdistInf<T><<<CUDA_BLOCKS(device_id, out_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, input_x,
                                                                 input_y, output, out_temp, x_row, y_row, col, p, batch);
    printf("CdistInfOver\n");                                                  
  } else if (p == 1.0) {
    printf("CdistOne\n");
    CdistOne<T><<<CUDA_BLOCKS(device_id, out_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, input_x,
                                                                 input_y, output, out_temp, x_row, y_row, col, p, batch);
    printf("CdistOneOver\n");                                                             
  } else if (p == 2.0) {
    printf("CdistTwo\n");
    CdistTwo<T><<<CUDA_BLOCKS(device_id, out_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, input_x,
                                                                 input_y, output, out_temp, x_row, y_row, col, p, batch);
    printf("CdistTwoOver\n");
  } else {
    printf("CdistP\n");
    CdistP<T><<<CUDA_BLOCKS(device_id, out_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, input_x,
                                                                 input_y, output, out_temp, x_row, y_row, col, p, batch);
    printf("CdistPOver\n");
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    printf("CUDA Error: %s\n", cudaGetErrorString(err));
    // Possibly: exit(-1) if program cannot continue....
  }
  cudaFree(out_temp);
  return;
}


template
CUDA_LIB_EXPORT void CalCdist<half>(size_t out_size, half *input_x, half *input_y, half *output, int64_t x_row,
                                    int64_t y_row, int64_t col, double p, int64_t batch,
                                    const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalCdist<float>(size_t out_size, float *input_x, float *input_y, float *output, int64_t x_row,
                                     int64_t y_row, int64_t col, double p, int64_t batch,
                                     const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalCdist<double>(size_t out_size, double *input_x, double *input_y, double *output, int64_t x_row,
                                      int64_t y_row, int64_t col, double p, int64_t batch,
                                      const uint32_t &device_id, cudaStream_t cuda_stream);

