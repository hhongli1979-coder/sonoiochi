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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/istft_impl.cuh"
#include <iostream>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"

namespace {
__host__ void CatchCudaError(std::string message) {
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) {
    std::cout << "CUDA Error: " << message << " | Error Number: " << status << " " << cudaGetErrorString(status);
  }
}
__forceinline__ __device__ void ISTFTSquare(Complex128 *tmp, Complex128 *res) { *res = (*tmp) * (*tmp); }

template <typename T>
__forceinline__ __device__ void ISTFTAssign(T *tmp, Complex128 *res) {
  (*res).real(static_cast<double>(*tmp));
}

template <>
__forceinline__ __device__ void ISTFTAssign(Complex128 *tmp, Complex128 *res) {
  *res = *tmp;
}

template <>
__forceinline__ __device__ void ISTFTAssign(Complex64 *tmp, Complex128 *res) {
  (*res).real(static_cast<double>((*tmp).real()));
  (*res).imag(static_cast<double>((*tmp).imag()));
}

template <typename T>
__forceinline__ __device__ void ISTFTCToY(T *y, const int64_t idx, Complex128 *res) {
  y[idx] = static_cast<T>((*res).real());
}

template <>
__forceinline__ __device__ void ISTFTCToY(Complex64 *y, const int64_t idx, Complex128 *res) {
  y[idx].real(static_cast<float>((*res).real()));
  y[idx].imag(static_cast<float>((*res).imag()));
}

template <>
__forceinline__ __device__ void ISTFTCToY(Complex128 *y, const int64_t idx, Complex128 *res) {
  y[idx] = *res;
}
}  // namespace

template <typename T>
__global__ void PadingWindow(Complex128 *window_temp, T *window, const int64_t left, const int64_t win_length) {
  printf("\nwin_length = %lld\n", win_length);
  printf("left = %lld\n", left);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < win_length; i += blockDim.x * gridDim.x) {
    ISTFTAssign<T>(window + i, window_temp + i + left);
    ISTFTSquare(window_temp + i + left, window_temp + i + left);
    printf("window_temp[%lld] : %lf + %lfi\t", i + left, window_temp[i + left].real(), window_temp[i + left].imag());
  }
}

__global__ void WindowEnvelop1(Complex128 *window_envelop, Complex128 *window_temp, const int64_t n_frames,
                               const int64_t n_fft, const int64_t hop_length, const int64_t envelop_dim,
                               const int64_t num) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num; i += blockDim.x * gridDim.x) {
    const int64_t row = i / n_frames, col = i % n_frames;
    const int64_t target_row = col * hop_length + row;
    const int64_t target_col = col - (target_row - n_fft + hop_length) / hop_length;
    window_envelop[target_row * envelop_dim + target_col] = window_temp[row];
  }
}

__global__ void WindowEnvelop2(Complex128 *window_envelop, const int64_t expected_out_signal_len,
                               const int64_t envelop_dim) {
  Complex128 LowestValue{1e-11, 0};
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < expected_out_signal_len; i += gridDim.x * blockDim.x) {
    const int64_t pos0 = i * envelop_dim;
    Complex128 res{0.0, 0.0};
    for (int j = 0; j < envelop_dim; ++j) {
      res += window_envelop[pos0 + j];
    }
    res += LowestValue;
    window_envelop[pos0] = res;
  }
}

template <typename T>
__global__ void ReconstructFullMatrix(const int64_t n_fft, const int64_t n_frames, const int64_t fft_size,
                                      const bool onesided, const int64_t full_x_inner_size, const int64_t num,
                                      const int64_t origin_x_inner_size, T *origin_x, Complex128 *full_x) {
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < num; idx += blockDim.x * gridDim.x) {
    const int64_t batch = idx / full_x_inner_size, id = idx % full_x_inner_size;
    const int64_t row = id / n_frames, col = id % n_frames;
    if (onesided && row >= fft_size) {
      int64_t real_row = n_fft - row;
      full_x[idx] = mindspore::utils::conj(origin_x[batch * origin_x_inner_size + real_row * n_frames + col]);
    } else {
      full_x[idx] = origin_x[batch * origin_x_inner_size + row * n_frames + col];
    }
  }
}

__global__ void ReverseSTFT(Complex128 *y_envelop, const int64_t y_envelop_inner_size, const int64_t envelop_dim,
                            Complex128 *full_x, const int64_t full_x_inner_size, const int64_t n_fft,
                            const int64_t n_frames, const int64_t hop_length, const int64_t num,
                            const Complex128 norm_coe) {
  const Complex128 complex_n_fft{static_cast<double>(n_fft)};
  double KISTFTPI{3.14159265358979323846};
  Complex128 kISTFTI{0, 1};
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < num; idx += blockDim.x * gridDim.x) {
    const int64_t batch = idx / full_x_inner_size, id = idx % full_x_inner_size;
    const int64_t i = id / n_frames, j = id % n_frames;
    const int64_t pos0 = batch * full_x_inner_size;
    Complex128 tmp{0.0, 0.0};
    for (int k = 0; k < n_fft; ++k) {
      tmp += full_x[pos0 + k * n_frames + j] * (exp(kISTFTI * (2 * KISTFTPI * i * k / n_fft)) / complex_n_fft);
    }
    tmp *= norm_coe;
    int64_t row = j * hop_length + i;
    int64_t col = j - (row - n_fft + hop_length) / hop_length;
    y_envelop[batch * y_envelop_inner_size + row * envelop_dim + col] = tmp;
  }
}

template <typename T>
__global__ void ISTFTOut(T *y, const int64_t _len, const int64_t out_signal_len, Complex128 *y_envelop,
                         const int64_t y_envelop_inner_size, Complex128 *window_envelop, const int64_t envelop_dim,
                         const int64_t start, const int64_t num) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num; i += blockDim.x * gridDim.x) {
    const int64_t batch = i / _len, id = i % _len;
    const int64_t pos0 = batch * y_envelop_inner_size + (start + id) * envelop_dim;
    Complex128 val_y{0, 0};
    for (int j = 0; j < envelop_dim; ++j) {
      val_y += y_envelop[pos0 + j];
    }
    Complex128 val_w = window_envelop[(start + id) * envelop_dim];
    Complex128 res = val_y / val_w;
    ISTFTCToY<T>(y, batch * out_signal_len + id, &res);
  }
}

template <typename X_T, typename W_T, typename Y_T>
void CudaISTFT(const int64_t output_size, X_T *x, W_T *window, Y_T *y, Complex128 *full_x, Complex128 *y_envelop,
               Complex128 *window_temp, Complex128 *window_envelop, const Complex128 norm_coe, const bool onesided,
               const bool center, const int64_t n_fft, const int64_t hop_length, const int64_t win_length,
               const int64_t fft_size, const int64_t n_frames, const int64_t expected_out_signal_len,
               const int64_t out_signal_len, const int64_t batches, const int64_t envelop_dim, const uint32_t device_id,
               cudaStream_t stream) {
  const size_t y_type_size = sizeof(Y_T);
  const size_t unit_size = sizeof(Complex128);
  const int64_t full_x_inner_size = n_fft * n_frames;
  const int64_t x_inner_size = fft_size * n_frames;
  const int64_t y_envelop_inner_size = expected_out_signal_len * envelop_dim;
  // Set y to zero
  cudaMemset(static_cast<void *>(y), 0, static_cast<size_t>(output_size) * y_type_size);
  //  set y_envelop to zero
  cudaMemset(static_cast<void *>(y_envelop), 0,
             static_cast<size_t>(batches * expected_out_signal_len * envelop_dim) * unit_size);
  // set window_temp and window_envelop to all zero
  cudaMemset(static_cast<void *>(window_temp), 0, static_cast<size_t>(n_fft) * unit_size);
  cudaMemset(static_cast<void *>(window_envelop), 0,
             static_cast<size_t>(expected_out_signal_len * envelop_dim) * unit_size);

  // padding window in both sides
  const int64_t left = win_length != n_fft ? (n_fft - win_length) / 2 : 0;
  std::cout << "\nWindow_temp :\n";
  PadingWindow<W_T><<<1, 1, 0, stream>>>(window_temp, window, left, win_length);
  CatchCudaError("PadingWindow failed.");
  cudaDeviceSynchronize();

  // compute window_envelop
  WindowEnvelop1<<<1, 1, 0, stream>>>(window_envelop, window_temp, n_frames, n_fft, hop_length, envelop_dim,
                                      full_x_inner_size);
  cudaDeviceSynchronize();
  CatchCudaError("WindowEnvelop1 failed.");

  WindowEnvelop2<<<1, 1, 0, stream>>>(window_envelop, expected_out_signal_len, envelop_dim);
  CatchCudaError("WindowEnvelop2 failed.");

  // reconstruct full stft matrix whose space will be reused in each batch
  ReconstructFullMatrix<X_T><<<1, 1, 0, stream>>>(n_fft, n_frames, fft_size, onesided, full_x_inner_size,
                                                  full_x_inner_size * batches, x_inner_size, x, full_x);
  CatchCudaError("ReconstructFullMatrix failed.");
  cudaDeviceSynchronize();

  // reverse stft
  ReverseSTFT<<<1, 1, 0, stream>>>(y_envelop, y_envelop_inner_size, envelop_dim, full_x, full_x_inner_size, n_fft,
                                   n_frames, hop_length, full_x_inner_size * batches, norm_coe);
  CatchCudaError("ReverseSTFT failed.");
  cudaDeviceSynchronize();

  // compute y_envelop's slice index
  const int64_t start = center ? n_fft / 2 : 0;
  const int64_t _len =
    expected_out_signal_len - start < out_signal_len ? expected_out_signal_len - start : out_signal_len;
  // write res to output
  ISTFTOut<Y_T><<<1, 1, 0, stream>>>(y, _len, out_signal_len, y_envelop, y_envelop_inner_size, window_envelop,
                                     envelop_dim, start, batches * _len);
  CatchCudaError("ISTFTOut failed.");
  cudaDeviceSynchronize();

  return;
}

#define ISTFT_GPU_IMPL_REG(X_T, W_T, Y_T)                                                                     \
  template CUDA_LIB_EXPORT void CudaISTFT(                                                                    \
    const int64_t output_size, X_T *x, W_T *window, Y_T *y, Complex128 *full_x, Complex128 *y_envelop,        \
    Complex128 *window_temp, Complex128 *window_envelop, const Complex128 norm_coe, const bool onesided,      \
    const bool center, const int64_t n_fft, const int64_t hop_length, const int64_t win_length,               \
    const int64_t fft_size, const int64_t n_frames, const int64_t expected_out_signal_len,                    \
    const int64_t out_signal_len, const int64_t batches, const int64_t envelop_dim, const uint32_t device_id, \
    cudaStream_t stream);

ISTFT_GPU_IMPL_REG(Complex64, float, Complex64)

ISTFT_GPU_IMPL_REG(Complex64, double, Complex128)

ISTFT_GPU_IMPL_REG(Complex64, Complex64, Complex64)

ISTFT_GPU_IMPL_REG(Complex64, Complex128, Complex128)

ISTFT_GPU_IMPL_REG(Complex128, float, Complex128)

ISTFT_GPU_IMPL_REG(Complex128, double, Complex128)

ISTFT_GPU_IMPL_REG(Complex128, Complex64, Complex128)

ISTFT_GPU_IMPL_REG(Complex128, Complex128, Complex128)

ISTFT_GPU_IMPL_REG(Complex64, float, float)

ISTFT_GPU_IMPL_REG(Complex64, double, double)

ISTFT_GPU_IMPL_REG(Complex128, float, double)

ISTFT_GPU_IMPL_REG(Complex128, double, double)
