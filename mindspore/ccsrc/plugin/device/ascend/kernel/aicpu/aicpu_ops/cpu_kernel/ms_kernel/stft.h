/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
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

/*!
 * \file stft.h
 * \brief
 */
#ifndef AICPU_KERNELS_NORMALIZED_STFT_H_
#define AICPU_KERNELS_NORMALIZED_STFT_H_

#include "cpu_ops_kernel.h"

namespace aicpu {
class STFTCpuKernel : public CpuKernel {
 public:
  STFTCpuKernel() = default;
  ~STFTCpuKernel() override = default;

 protected:
  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  int64_t len;
  int64_t batch;
  int64_t n_fft;
  int64_t n_fft_real;
  int64_t hop_length;
  int64_t win_length;
  int64_t n_frames;
  int64_t left;
  bool normalized;
  bool onesided;
  DataType input_type;
  DataType window_type;

  uint32_t STFTCheck(CpuKernelContext &ctx);

  template <typename T, typename S, typename V>
  uint32_t STFTComputeReal(CpuKernelContext &ctx, const int64_t option);

  template <typename T, typename S, typename V>
  uint32_t STFTComputeComplex(CpuKernelContext &ctx, const int64_t option);
};
}  // namespace aicpu
#endif
