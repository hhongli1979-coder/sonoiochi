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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_DENSE_TO_DENSE_SET_OPERATION_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_DENSE_TO_DENSE_SET_OPERATION_GPU_KERNEL_H_

#include <vector>
#include <memory>
#include <map>
#include <string>
#include <utility>
#include "mindspore/core/ops/densetodense_set_operation.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/factory/ms_factory.h"

namespace mindspore {
namespace kernel {
class DenseToDenseSetOperationGpuKernelMod : public NativeGpuKernelMod {
 public:
  DenseToDenseSetOperationGpuKernelMod() { ResetResource(); }
  ~DenseToDenseSetOperationGpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) {
    std::cout << "Start Launch\n";

    return kernel_func_(this, inputs, workspace, outputs, stream_ptr);
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) override;

 protected:
  void SyncData() override;
  std::vector<KernelAttr> GetOpSupport() override;
  std::vector<KernelTensorPtr> GetOutputs() override { return outputs_; }

 private:
  void ResetResource() noexcept;
  template <typename T>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<AddressPtr> &outputs, void *stream_ptr);

  using DenseToDenseSetOperationLaunchFunc =
    std::function<bool(DenseToDenseSetOperationGpuKernelMod *, const std::vector<AddressPtr> &,
                       const std::vector<AddressPtr> &, const std::vector<AddressPtr> &, void *)>;
  static std::vector<std::pair<KernelAttr, DenseToDenseSetOperationLaunchFunc>> func_list_;
  DenseToDenseSetOperationLaunchFunc kernel_func_;
  cudaStream_t cuda_stream_;
  size_t input_size_ = 0;
  std::vector<int64_t> x_1_shape{};
  std::vector<size_t> x_1_shape_{};
  std::vector<size_t> x_2_shape_{};
  std::vector<KernelTensorPtr> inputs_ = {};
  std::vector<KernelTensorPtr> outputs_ = {};
  size_t x_1_size_ = 0;
  size_t x_2_size_ = 0;
  size_t x_1_last_dim_;
  size_t x_2_last_dim_;
  size_t groupshape_;
  std::string set_operation_;
  size_t dims_number_;
  int64_t output_length_;
  std::vector<int64_t> indices_shape_vec;
  std::vector<int64_t> value_shape_vec;
  std::vector<int64_t> shape_shape_vec;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_DENSE_TO_DENSE_SET_OPERATION_GPU_KERNEL_H_
