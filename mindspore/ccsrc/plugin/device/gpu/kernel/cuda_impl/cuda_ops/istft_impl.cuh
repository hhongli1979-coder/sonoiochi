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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_ISTFT_IMPL_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_ISTFT_IMPL_CUH_
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_device_info.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"

template <typename T>
using Complex = mindspore::utils::Complex<T>;
using Complex64 = Complex<float>;
using Complex128 = Complex<double>;

template <typename X_T, typename W_T, typename Y_T>
CUDA_LIB_EXPORT void CudaISTFT(const int64_t output_size, X_T *x, W_T *window, Y_T *y, Complex128 *full_x,
                               Complex128 *y_envelop, Complex128 *window_temp, Complex128 *window_envelop,
                               const Complex128 norm_coe, const bool onesided, const bool center, const int64_t n_fft,
                               const int64_t hop_length, const int64_t win_length, const int64_t fft_size,
                               const int64_t n_frames, const int64_t expected_out_signal_len,
                               const int64_t out_signal_len, const int64_t batches, const int64_t envelop_dim,
                               const uint32_t device_id, cudaStream_t stream);

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_ISTFT_IMPL_CUH_
