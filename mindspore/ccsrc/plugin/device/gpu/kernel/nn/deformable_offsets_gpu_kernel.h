/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_DEFORMABLE_OFFSET_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_DEFORMABLE_OFFSET_H_

#include <vector>
#include <string>
#include <memory>
#include <algorithm>
#include <functional>
#include <map>
#include "ops/deformable_offsets.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
class DeformableOffsetsGpuKernelMod : public NativeGpuKernelMod {
 public:
  DeformableOffsetsGpuKernelMod() {}
  ~DeformableOffsetsGpuKernelMod() override {}

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override;
  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;
  std::vector<KernelAttr> GetOpSupport() override;

 private:
  using LaunchKernelFunc =
    std::function<bool(DeformableOffsetsGpuKernelMod *, const std::vector<kernel::AddressPtr> &,
                       const std::vector<kernel::AddressPtr> &, const std::vector<kernel::AddressPtr> &, void *)>;
  static std::vector<std::pair<KernelAttr, LaunchKernelFunc>> func_list_;
  template <class T>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<AddressPtr> &outputs, void *stream_ptr);
  bool CheckParam(const std::shared_ptr<ops::DeformableOffsets> &kernel);

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs,
             const std::map<uint32_t, tensor::TensorPtr> &others = std::map<uint32_t, tensor::TensorPtr>()) override;

  // attrs
  std::vector<int64_t> strides_;
  std::vector<int64_t> pads_;
  std::vector<int64_t> kernel_size_;
  std::vector<int64_t> dilations_;
  std::string data_format_;
  int64_t deformable_groups_;
  bool modulated_;

  // Constant value
  LaunchKernelFunc kernel_func_{};
  size_t type_size_;
  // axis
  size_t n_axis_;
  size_t c_axis_;
  size_t h_axis_;
  size_t w_axis_;

  // Dynamic value
  size_t position_grid_num_;
  // x shape
  int64_t n_;
  int64_t c_;
  int64_t x_h_;
  int64_t x_w_;
  // output shape
  int64_t output_h_;
  int64_t output_w_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_DEFORMABLE_OFFSET_H_
