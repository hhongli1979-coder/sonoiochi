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
#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_SPARSE_SPARSE_TO_SPARSE_SET_OPERATION_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_SPARSE_SPARSE_TO_SPARSE_SET_OPERATION_GPU_KERNEL_H_

#include <vector>
#include <memory>
#include <utility>
#include <map>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/factory/ms_factory.h"
#include "mindspore/core/ops/sparsetosparse_set_operation.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace kernel {
//extern int sparse_ndims;
class SparseToSparseSetOperationGpuKernelMod : public NativeGpuKernelMod {
 public:
  SparseToSparseSetOperationGpuKernelMod() = default;
  ~SparseToSparseSetOperationGpuKernelMod() override = default;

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
  std::string kernel_name_;

  template <typename S>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<AddressPtr> &outputs, void *stream_ptr);

  using SparseToSparseSetOperationLaunchFunc =
    std::function<bool(SparseToSparseSetOperationGpuKernelMod *, const std::vector<AddressPtr> &, const std::vector<AddressPtr> &,
                       const std::vector<AddressPtr> &, void *)>;
  static std::vector<std::pair<KernelAttr, SparseToSparseSetOperationLaunchFunc>> func_list_;

  SparseToSparseSetOperationLaunchFunc kernel_func_;
  cudaStream_t cuda_stream_;
  std::vector<size_t> indices_shape_A;
  std::vector<size_t> output_shape_A;
  std::vector<size_t> indices_shape_B;
  std::vector<size_t> output_shape_B;
  std::vector<size_t> indices_shape;
  size_t indices_dims_A{0};
  size_t values_size_A{0};
  //int ndims_A;
  int num_elems_A;
  size_t output_elements_A;
  size_t input_elements_indices_A;
  size_t input_elements_values_A;
  size_t input_elements_output_shape_A;
  size_t indice_size_A{1};
  size_t value_size_A{1};

  size_t indices_dims_B{0};
  size_t values_size_B{0};
  int ndims_B;
  int ndims_A;
  int ndims;
  int sparse_ndims;
  //extern int ndims;
  int num_elems_B;
  size_t output_elements_B;
  size_t input_elements_indices_B;
  size_t input_elements_values_B;
  size_t input_elements_output_shape_B;
  size_t indice_size_B{1};
  size_t value_size_B{1};
  
  int64_t output_length_;
  size_t dims_number_;
  size_t x_1_size_ = 0;
  size_t x_2_size_ = 0;
  size_t groupshape_;
  //std::vector<int64_t> x_1_shape{};
  std::vector<size_t> x_1_shape_{};
  std::vector<size_t> x_2_shape_{};
  size_t x_1_last_dim_;
  size_t x_2_last_dim_;
  std::string set_operation_;

  size_t a_indices_size_ = 0;
  size_t a_values_size_ = 0;
  size_t a_shape_size_ = 0;
  size_t b_indices_size_ = 0;
  size_t b_values_size_ = 0;
  size_t b_shape_size_ = 0;
  size_t indices_size_ = 0;      
  size_t values_size_ = 0;       
  
  std::vector<size_t> a_indices_shape_{};
  std::vector<size_t> a_values_shape_{};
  std::vector<size_t> a_shape_shape_{};
  std::vector<size_t> b_indices_shape_{};
  std::vector<size_t> b_values_shape_{};
  std::vector<size_t> b_shape_shape_{};
  std::vector<KernelTensorPtr> outputs_{};
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_SPARSE_SPARSE_TO_SPARSE_SET_OPERATION_GPU_KERNEL_H_
