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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_SPARSE_RAGGED_TENSOR_TO_SPARSE_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_SPARSE_RAGGED_TENSOR_TO_SPARSE_GPU_KERNEL_H_

#include <vector>
#include <memory>
#include <utility>
#include <map>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/factory/ms_factory.h"
namespace mindspore {
namespace kernel {
class RaggedTensorToSparseGpuKernelMod : public NativeGpuKernelMod {
public:
  RaggedTensorToSparseGpuKernelMod() { }
  ~RaggedTensorToSparseGpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    return kernel_func_(this, inputs, workspace, outputs, stream_ptr);
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override; 

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
              const std::vector<KernelTensorPtr> &outputs,
              const std::map<uint32_t, tensor::TensorPtr> &others = std::map<uint32_t, tensor::TensorPtr>()) override;

  
protected:
  std::vector<KernelAttr> GetOpSupport() override;

private:
  void ResetResource() noexcept;
  template <typename T, typename S>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<AddressPtr> &outputs, void *stream_ptr);
  using RaggedTensorToSparseLaunchFunc =
    std::function<bool(RaggedTensorToSparseGpuKernelMod *, const std::vector<AddressPtr> &, const std::vector<AddressPtr> &,
                       const std::vector<AddressPtr> &, void *)>;
  static std::vector<std::pair<KernelAttr, RaggedTensorToSparseLaunchFunc>> func_list_;
  RaggedTensorToSparseLaunchFunc kernel_func_;
  cudaStream_t cuda_stream_;

  //size
  size_t rt_nested_splits_size_ = 0;
  size_t rt_dense_values_size_ = 0;
  size_t splits_size_ = 0;       // sizeof(T)
  size_t values_size_ = 0;       // sizeof(S)
  size_t indices_index_size = 0;
  size_t indices_temp_size = 0;
  size_t row_count_size = 0;
  size_t static_count_size = 0;
  size_t shape_index_size = 0;
  size_t shape_temp_size = 0;
  size_t len_each_row_size = 0;
  size_t value_shape_size = 0;
  size_t error_flag_size = 0;
  size_t rank_ = 0;
  size_t value_dim_ = 0;
  std::vector<size_t> len_each_row{};
  std::vector<size_t> rt_nested_splits_shape_{};
  std::vector<size_t> rt_dense_values_shape_{};
};
}  // namespace kernel
}  // namespace mindspore
#endif //MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_SPARSE_RAGGED_TENSOR_TO_SPARSE_GPU_KERNEL_H_