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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_STFT_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_STFT_CPU_KERNEL_H_

#include <functional>
#include <memory>
#include <vector>
#include <iostream>
#include <string>
#include <map>
#include <utility>
#include <algorithm>
#include <unordered_map>
#include "mindspore/core/abstract/utils.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/stft_impl.cuh"
#include "plugin/factory/ms_factory.h"

namespace mindspore {
namespace kernel {

const Complex128 kSTFTComplexZero{0, 0};
class STFTGpuKernelMod : public NativeGpuKernelMod {
 public:
  STFTGpuKernelMod() = default;
  ~STFTGpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    return kernel_func_(this, inputs, workspace, outputs, stream_ptr);
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) override;

 protected:
  std::vector<KernelAttr> GetOpSupport() override;

 private:
  template <typename T, typename S, typename R>
  bool LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<kernel::AddressPtr> &outputs, void *stream_ptr);
  using STFTLaunchFunc = std::function<bool(STFTGpuKernelMod *, const std::vector<AddressPtr> &,
                                            const std::vector<AddressPtr> &, const std::vector<AddressPtr> &, void *)>;
  static std::vector<std::pair<KernelAttr, STFTLaunchFunc>> func_list_;
  STFTLaunchFunc kernel_func_;
  
  cudaStream_t cuda_stream_;
  TypeId window_type_{kTypeUnknown};

  std::vector<int64_t> signal_shape_;
  bool normalized_;
  bool onesided_;
  bool has_batches_{false};

  int64_t n_fft_;
  int64_t fft_length_;  // relative to n_fft_ and onesided_, refer to w in formular
  int64_t hop_length_;
  int64_t win_length_;
  int64_t batches_{1};  // batch size when input is 2D (without vmap)
  int64_t signal_len_;  // last dimension of input
  int64_t n_frames_;    // num of windows
  int64_t window_left_;
  bool pad_window_{false};
  Complex128 norm_coe_{1.0, 0};
  size_t parallel_num_;  // batches_ * w

  // for vmap
  int64_t batch_rank_{0};
  int64_t vmap_batches_{1};
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_STFT_CPU_KERNEL_H_
