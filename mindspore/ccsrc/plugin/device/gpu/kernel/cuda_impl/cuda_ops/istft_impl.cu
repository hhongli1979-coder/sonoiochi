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
    printf("window_temp[%lld] : %lf + %lfi\t", i + left, window_temp[i + left].real(), window_temp[i + left].imag());
  }
}

__global__ void WindowEnvelop(Complex128 *window_envelop, Complex128 *window_temp, const int64_t n_fft,
                              const int64_t n_frames, const int64_t hop_length) {
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n_fft; j += blockDim.x * gridDim.x) {
    Complex128 res;
    ISTFTSquare(window_temp + j, &res);
    printf("\nwindow_temp[%d]'s square : %lf + %lf\n", j, res.real(), res.imag());
    for (int i = 0; i < n_frames; ++i) {
      window_envelop[i * hop_length + j] += res;
    }
  }
}

__global__ void AddEps(Complex128 *window_envelop, const int64_t len) {
  Complex128 LowestValue{1e-11, 0};
  Complex128 Zero{0, 0};
  printf("If LowestValue is greaterthan zero : %d",
         static_cast<int>(mindspore::utils::abs(LowestValue) > mindspore::utils::abs(Zero)));
  printf("\nkISTFTLowestValue : %lf + %lfi\n", LowestValue.real(), LowestValue.imag());
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < len; i += blockDim.x * gridDim.x) {
    window_envelop[i] =
      mindspore::utils::abs(window_envelop[i]) < mindspore::utils::abs(LowestValue) ? LowestValue : window_envelop[i];
    printf("window_envelop[%d] : %lf + %lfi\t", i, window_envelop[i].real(), window_envelop[i].imag());
  }
}

template <typename T>
__global__ void ReconstructFullMatrix(const int64_t n_fft, const int64_t n_frames, const int64_t fft_size,
                                      const bool onesided, const int64_t cur_batch_start_index, T *origin_x,
                                      Complex128 *full_x) {
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n_fft * n_frames; idx += blockDim.x * gridDim.x) {
    int64_t row = idx / n_frames, col = idx % n_frames;
    if (onesided && row >= fft_size) {
      int64_t real_row = n_fft - row;
      full_x[row * n_frames + col] =
        mindspore::utils::conj(origin_x[cur_batch_start_index + real_row * n_frames + col]);
    } else {
      ISTFTAssign<T>(origin_x + cur_batch_start_index + row * n_frames + col, full_x + row * n_frames + col);
    }
  }
}

__global__ void ReverseSTFT(Complex128 *y_envelop, Complex128 *full_x, const int64_t n_fft, const int64_t n_frames,
                            const int64_t hop_length, const Complex128 norm_coe) {
  const Complex128 complex_n_fft{static_cast<double>(n_fft)};
  double KISTFTPI{3.14159265358979323846};
  Complex128 kISTFTI{0, 1};
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n_fft * n_frames; idx += blockDim.x * gridDim.x) {
    int64_t i = idx / n_frames, j = idx % n_frames;
    Complex128 tmp{0, 0};
    for (int64_t k = 0; k < n_fft; ++k) {
      tmp += full_x[k * n_frames + j] * (exp(kISTFTI * (2 * KISTFTPI * i * k / n_fft)) / complex_n_fft);
    }
    tmp *= norm_coe;
    y_envelop[j * hop_length + i] += tmp;
  }
}

template <typename T>
__global__ void ISTFTOut(T *y, Complex128 *y_envelop, Complex128 *window_envelop, const int64_t out_start_index,
                         const int64_t start, const int64_t _len, cudaStream_t stream) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < _len; i += blockDim.x * gridDim.x) {
    Complex128 res = y_envelop[start + i] / window_envelop[start + i];
    ISTFTCToY<T>(y, out_start_index + i, &res);
  }
}

template <typename X_T, typename W_T, typename Y_T>
void CudaISTFT(const int64_t output_size, X_T *x, W_T *window, Y_T *y, Complex128 *full_x, Complex128 *y_envelop,
               Complex128 *window_temp, Complex128 *window_envelop, const Complex128 norm_coe, const bool onesided,
               const bool center, const int64_t n_fft, const int64_t hop_length, const int64_t win_length,
               const int64_t fft_size, const int64_t n_frames, const int64_t expected_out_signal_len,
               const int64_t out_signal_len, const int64_t batches, const uint32_t device_id, cudaStream_t stream) {
  const size_t y_type_size = sizeof(Y_T);
  const size_t unit_size = sizeof(Complex128);
  // Set y to zero
  cudaMemset(static_cast<void *>(y), 0, static_cast<size_t>(output_size) * y_type_size);
  // set window_temp and window_envelop to all zero
  cudaMemset(static_cast<void *>(window_temp), 0, static_cast<size_t>(n_fft) * unit_size);
  cudaMemset(static_cast<void *>(window_envelop), 0, static_cast<size_t>(expected_out_signal_len) * unit_size);
  // padding window in both sides
  const int64_t left = win_length != n_fft ? (n_fft - win_length) / 2 : 0;
  std::cout << "\nWindow_temp :\n";
  PadingWindow<W_T><<<1, 1, 0, stream>>>(window_temp, window, left, win_length);
  CatchCudaError("PadingWindow failed.");
  cudaDeviceSynchronize();
  // compute window_envelop
  WindowEnvelop<<<1, 1, 0, stream>>>(window_envelop, window_temp, n_fft, n_frames, hop_length);
  cudaDeviceSynchronize();
  CatchCudaError("WindowEnvelop failed.");
  // add eps if window_envelop is zero
  std::cout << "\nwindow_envelop :\n";
  AddEps<<<1, 1, 0, stream>>>(window_envelop, expected_out_signal_len);
  CatchCudaError("AddEps failed.");
  cudaDeviceSynchronize();
  // compute y_envelop's slice index
  const int64_t start = center ? n_fft / 2 : 0;
  int64_t _len = expected_out_signal_len - start < out_signal_len ? expected_out_signal_len - start : out_signal_len;
  for (int64_t batch = 0; batch < batches; ++batch) {
    int64_t cur_batch_start_index = batch * fft_size * n_frames;
    // reconstruct full stft matrix whose space will be reused in each batch
    ReconstructFullMatrix<X_T>
      <<<1, 1, 0, stream>>>(n_fft, n_frames, fft_size, onesided, cur_batch_start_index, x, full_x);
    CatchCudaError("ReconstructFullMatrix failed.");
    cudaDeviceSynchronize();
    //  set y_envelop to zero
    cudaMemset(static_cast<void *>(y_envelop), 0, static_cast<size_t>(expected_out_signal_len) * unit_size);
    // reverse stft
    ReverseSTFT<<<1, 1, 0, stream>>>(y_envelop, full_x, n_fft, n_frames, hop_length, norm_coe);
    CatchCudaError("ReverseSTFT failed.");
    cudaDeviceSynchronize();
    // write res to output
    int64_t out_start_index = batch * out_signal_len;
    ISTFTOut<Y_T><<<1, 1, 0, stream>>>(y, y_envelop, window_envelop, out_start_index, start, _len, stream);
    CatchCudaError("ISTFTOut failed.");
    cudaDeviceSynchronize();
  }
  return;
}

#define ISTFT_GPU_IMPL_REG(X_T, W_T, Y_T)                                                                \
  template CUDA_LIB_EXPORT void CudaISTFT(                                                               \
    const int64_t output_size, X_T *x, W_T *window, Y_T *y, Complex128 *full_x, Complex128 *y_envelop,   \
    Complex128 *window_temp, Complex128 *window_envelop, const Complex128 norm_coe, const bool onesided, \
    const bool center, const int64_t n_fft, const int64_t hop_length, const int64_t win_length,          \
    const int64_t fft_size, const int64_t n_frames, const int64_t expected_out_signal_len,               \
    const int64_t out_signal_len, const int64_t batches, const uint32_t device_id, cudaStream_t stream);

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
