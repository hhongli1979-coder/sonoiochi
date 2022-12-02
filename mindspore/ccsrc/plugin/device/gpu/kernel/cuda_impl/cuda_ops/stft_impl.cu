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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/stft_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"

template <typename T>
__forceinline__ __device__ __host__ void STFTAssign(const T &tmp, Complex128 *res) {
  (*res).real(static_cast<double>(tmp));
}

template <>
__forceinline__ __device__ __host__ void STFTAssign(const Complex64 &tmp, Complex128 *res) {
  (*res).real(static_cast<double>(tmp.real()));
  (*res).real(static_cast<double>(tmp.imag()));
}

template <>
__forceinline__ __device__ __host__ void STFTAssign(const Complex128 &tmp, Complex128 *res) {
  *res = tmp;
}

template <typename T>
__forceinline__ __device__ __host__ void STFTOutFunc(T *output, int64_t *idx, const Complex128 &res) {
  output[*idx] = res;
  *idx += 1;
}

template <>
__forceinline__ __device__ __host__ void STFTOutFunc(Complex64 *output, int64_t *idx, const Complex128 &res) {
  output[*idx].real(static_cast<float>(res.real()));
  output[*idx].imag(static_cast<float>(res.imag()));
  *idx += 1;
}

template <typename X_T, typename W_T, typename Y_T>
__global__ void STFT_Kernel(X_T *signal, W_T *window_paded, Y_T *output, const int64_t signal_len, const int64_t n_fft,
                            const int64_t fft_length, const int64_t n_frames, const int64_t hop_length,
                            const Complex128 norm_coe, const size_t parallel_num) {
  for (int64_t i = blockIdx.x + blockDim.x + threadIdx.x; i < parallel_num; i += blockDim.x * gridDim.x) {
    int64_t batch_index = i / fft_length;
    int64_t w = i % fft_length;
    int64_t input_index_start = batch_index * signal_len;
    int64_t output_index = i * n_frames;

    const Complex128 kSTFTComplexZero{0.0, 0.0};
    const Complex128 kSTFTNegI{0, -1};
    const double KSTFTPI = 3.14159265358979323846;
    Complex128 complex_w;
    Complex128 complex_input;
    Complex128 temp;

    for (int64_t m = 0; m < n_frames; m++) {
      temp = kSTFTComplexZero;
      for (int64_t k = 0; k < n_fft; k++) {
        complex_w = kSTFTComplexZero;
        complex_input = kSTFTComplexZero;
        STFTAssign<X_T>(signal[input_index_start + m * hop_length + k], &complex_input);
        STFTAssign<W_T>(window_paded[k], &complex_w);
        temp += complex_w * complex_input * exp(kSTFTNegI * (2.0 * KSTFTPI * w * k / n_fft));
      }
      temp *= norm_coe;
      STFTOutFunc(output, &output_index, temp);
    }
  }
}

template <typename X_T, typename W_T, typename Y_T>
void STFT_(X_T *signal, W_T *window_paded, Y_T *output, const int64_t signal_len, const int64_t n_fft,
           const int64_t fft_length, const int64_t n_frames, const int64_t hop_length, const Complex128 norm_coe,
           const size_t parallel_num, const uint32_t device_id, cudaStream_t stream) {
  STFT_Kernel<X_T, W_T, Y_T><<<1, 1, 0, stream>>>(signal, window_paded, output, signal_len, n_fft, fft_length, n_frames,
                                                  hop_length, norm_coe, parallel_num);
}

#define STFT_GPU_IMPL_REG(X_T, W_T, Y_T)                                                                              \
  template CUDA_LIB_EXPORT void STFT_(X_T *signal, W_T *window_paded, Y_T *output, const int64_t signal_len,          \
                                      const int64_t n_fft, const int64_t fft_length, const int64_t n_frames,          \
                                      const int64_t hop_length, const Complex128 norm_coe, const size_t parallel_num, \
                                      const uint32_t device_id, cudaStream_t stream);

STFT_GPU_IMPL_REG(float, float, Complex64)

STFT_GPU_IMPL_REG(float, double, Complex128)

STFT_GPU_IMPL_REG(float, Complex64, Complex64)

STFT_GPU_IMPL_REG(float, Complex128, Complex128)

STFT_GPU_IMPL_REG(double, float, Complex128)

STFT_GPU_IMPL_REG(double, double, Complex128)

STFT_GPU_IMPL_REG(double, Complex64, Complex128)

STFT_GPU_IMPL_REG(double, Complex128, Complex128)

STFT_GPU_IMPL_REG(Complex64, float, Complex64)

STFT_GPU_IMPL_REG(Complex64, double, Complex128)

STFT_GPU_IMPL_REG(Complex64, Complex64, Complex64)

STFT_GPU_IMPL_REG(Complex64, Complex128, Complex128)

STFT_GPU_IMPL_REG(Complex128, float, Complex128)

STFT_GPU_IMPL_REG(Complex128, double, Complex128)

STFT_GPU_IMPL_REG(Complex128, Complex64, Complex128)

STFT_GPU_IMPL_REG(Complex128, Complex128, Complex128)
