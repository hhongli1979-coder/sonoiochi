/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_SPARSE_DENSE_TO_SPARSE_SET_OPERATION_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_SPARSE_DENSE_TO_SPARSE_SET_OPERATION_GPU_KERNEL_H_

#include <vector>
#include <memory>
#include <utility>
#include <set>
#include <map>
#include <string>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/factory/ms_factory.h"
#include "mindspore/core/ops/densetosparse_set_operation.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace kernel {
class DenseToSparseSetOperationGpuKernelMod : public NativeGpuKernelMod {
 public:
  DenseToSparseSetOperationGpuKernelMod() = default;
  ~DenseToSparseSetOperationGpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override{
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
  using DenseToSparseSetOperationLaunchFunc =
    std::function<bool(DenseToSparseSetOperationGpuKernelMod *, const std::vector<AddressPtr> &, const std::vector<AddressPtr> &,
                       const std::vector<AddressPtr> &, void *)>;
  static std::vector<std::pair<KernelAttr, DenseToSparseSetOperationLaunchFunc>> func_list_;
  DenseToSparseSetOperationLaunchFunc kernel_func_;
  cudaStream_t cuda_stream_;
  size_t a_size_ = 0;
  size_t b_indices_size_ = 0;
  size_t b_values_size_ = 0;
  size_t b_shape_size_ = 0;
  size_t indices_size_ = 0;
  size_t values_size_ = 0;
  std::vector<size_t> a_shape_{};
  std::vector<size_t> b_indices_shape_{};
  std::vector<size_t> b_values_shape_{};
  std::vector<size_t> b_shape_shape_{};
  std::vector<KernelTensorPtr> outputs_{};
  int64_t a_last_dim_;
  int64_t b_last_dim_;
  size_t dims_number_;
  std::string set_operation_;
  int64_t output_length_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_SPARSE_DENSE_TO_SPARSE_SET_OPERATION_KERNEL_H_