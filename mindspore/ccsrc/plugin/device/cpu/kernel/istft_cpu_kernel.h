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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ISTFT_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ISTFT_CPU_KERNEL_H_

#include <functional>
#include <memory>
#include <vector>
#include <iostream>
#include <string>
#include <complex>
#include <map>
#include <string.h>
#include <utility>
#include <algorithm>
#include <unordered_map>
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"

namespace mindspore {
namespace kernel {
using complex64 = std::complex<float>;
using complex128 = std::complex<double>;
const complex128 kISTFTI{0, 1};
const complex128 kISTFTComplexZero{0, 0};
const complex128 kISTFTLowestValue{1e-11, 0};
class ISTFTCpuKernelMod : public NativeCpuKernelMod {
 public:
  ISTFTCpuKernelMod() = default;
  ~ISTFTCpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override {
    return kernel_func_(this, inputs, workspace, outputs);
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) override;

 protected:
  std::vector<KernelAttr> GetOpSupport() override;

 private:
  template <typename X_T, typename W_T, typename Y_T>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<AddressPtr> &outputs);

  using ISTFTLaunchFunc = std::function<bool(ISTFTCpuKernelMod *, const std::vector<AddressPtr> &,
                                             const std::vector<AddressPtr> &, const std::vector<AddressPtr> &)>;
  static std::vector<std::pair<KernelAttr, ISTFTLaunchFunc>> func_list_;
  ISTFTLaunchFunc kernel_func_;

  bool normalized_;
  bool onesided_;
  bool center_;
  bool return_complex_;

  int64_t n_fft_;
  int64_t hop_length_;
  int64_t win_length_;
  int64_t fft_size_;  // frequency dim for output of stft
  int64_t n_frames_;  // frams used in origin signal
  int64_t expected_out_signal_length_;
  int64_t out_signal_len_;
  int64_t batches_;

  size_t unit_size_;

  ShapeVector x_shape_{};
  ShapeVector window_shape_{};
  ShapeVector y_shape_{};

  complex128 norm_coe_{1.0, 0};
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ISTFT_CPU_KERNEL_H_
