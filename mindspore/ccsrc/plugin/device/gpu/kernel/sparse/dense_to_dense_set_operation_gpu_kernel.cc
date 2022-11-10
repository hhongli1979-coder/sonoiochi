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

#include "plugin/device/gpu/kernel/sparse/dense_to_dense_set_operation_gpu_kernel.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/dense_to_dense_set_operation_impl.cuh"
#include <utility>
#include <algorithm>
#include <iostream>

namespace mindspore {
namespace kernel {
constexpr size_t kInput1Index = 0;
constexpr size_t kInput2Index = 1;
constexpr size_t ky_indicesIndex = 0;
constexpr size_t ky_valuesIndex = 1;
constexpr size_t ky_shapeIndex = 2;
constexpr size_t kintermediateResIndex = 0;
constexpr size_t kgroupIndicesIndex = 1;
constexpr size_t kshapeIndex = 2;
constexpr size_t kInput1Work = 3;
constexpr size_t kInput2Work = 4;
constexpr size_t kSeta_b = 0;
constexpr size_t kSetb_a = 1;
constexpr size_t kSetintersection = 2;
constexpr size_t kSetunion = 3;

bool DenseToDenseSetOperationGpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                                const std::vector<KernelTensorPtr> &inputs,
                                                const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr = std::dynamic_pointer_cast<ops::DenseToDenseSetOperation>(base_operator);
  kernel_name_ = kernel_ptr->name();
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the kernel type should be in "
                  << "[int8, int16, int32, int64, uint8, uint16], but got: " << kernel_attr;
  }
  is_need_retrieve_output_shape_ = true;
  kernel_func_ = func_list_[index].second;
  set_operation_ = kernel_ptr->get_set_operation();
  input_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kInput1Index).first);
  return true;
}

void DenseToDenseSetOperationGpuKernelMod::ResetResource() noexcept {
  x_1_shape_.clear();
  x_1_shape.clear();
  x_2_shape_.clear();
  input_size_list_.clear();
  output_size_list_.clear();
  workspace_size_list_.clear();
  indices_shape_vec.clear();
  value_shape_vec.clear();
  shape_shape_vec.clear();
}

int DenseToDenseSetOperationGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                                 const std::vector<KernelTensorPtr> &inputs,
                                                 const std::vector<KernelTensorPtr> &outputs,
                                                 const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  ResetResource();
  std::cout << "Start resize\n";

  for (const auto &input : inputs) {
    auto input_shape = input->GetShapeVector();
    if (!IsValidShape(input_shape)) {
      return KRET_UNKNOWN_SHAPE;
    }
  }
  outputs_ = outputs;
  x_1_shape = inputs.at(kInput1Index)->GetShapeVector();
  auto x_2_shape = inputs.at(kInput2Index)->GetShapeVector();
  (void)std::transform(x_1_shape.begin(), x_1_shape.end(), std::back_inserter(x_1_shape_),
                       [](int64_t x) { return x < 0 ? 0 : LongToSize(x); });
  (void)std::transform(x_2_shape.begin(), x_2_shape.end(), std::back_inserter(x_2_shape_),
                       [](int64_t x) { return x < 0 ? 0 : LongToSize(x); });
  x_1_size_ = std::accumulate(x_1_shape_.begin(), x_1_shape_.end(), 1, std::multiplies{});
  x_2_size_ = std::accumulate(x_2_shape_.begin(), x_2_shape_.end(), 1, std::multiplies{});
  dims_number_ = x_1_shape.size();
  x_1_last_dim_ = x_1_shape_[dims_number_ - 1];
  x_2_last_dim_ = x_2_shape_[dims_number_ - 1];
  input_size_list_.push_back(x_1_size_ * input_size_);
  input_size_list_.push_back(x_2_size_ * input_size_);
  workspace_size_list_.push_back((x_1_last_dim_ + x_2_last_dim_) * input_size_);
  workspace_size_list_.push_back((dims_number_ - 1) * sizeof(int64_t));
  workspace_size_list_.push_back(dims_number_ * sizeof(size_t));
  workspace_size_list_.push_back(x_1_size_ * input_size_);
  workspace_size_list_.push_back(x_2_size_ * input_size_);
  output_size_list_.push_back((x_1_size_ + x_2_size_) * dims_number_ * sizeof(int64_t));
  output_size_list_.push_back((x_1_size_ + x_2_size_) * input_size_);
  output_size_list_.push_back(x_1_shape_.size() * sizeof(int64_t));
  std::cout << "input_size_list_:\n";
  for (auto i = input_size_list_.begin(); i != input_size_list_.end(); i++) {
    std::cout << *i << ' ';
  }
  std::cout << "\nworkspace_size_list_:\n";
  for (auto i = workspace_size_list_.begin(); i != workspace_size_list_.end(); i++) {
    std::cout << *i << ' ';
  }
  std::cout << "\noutput_size_list_:\n";
  for (auto i = output_size_list_.begin(); i != output_size_list_.end(); i++) {
    std::cout << *i << ' ';
  }
  std::cout << "end resize\n";

  return KRET_OK;
}

void DenseToDenseSetOperationGpuKernelMod::SyncData() {
  std::cout << "start SyncData\n";

  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaStreamSynchronize(cuda_stream_),
                                     "For DenseToDenseSetOperation cudaStreamSynchronized failed");
  indices_shape_vec = {output_length_, int64_t(dims_number_)};
  value_shape_vec = {output_length_};
  shape_shape_vec = {int64_t(dims_number_)};
  outputs_[ky_indicesIndex]->SetShapeVector(indices_shape_vec);
  outputs_[ky_valuesIndex]->SetShapeVector(value_shape_vec);
  outputs_[ky_shapeIndex]->SetShapeVector(shape_shape_vec);
  std::cout << "end SyncData\n";

}

template <typename T>
bool DenseToDenseSetOperationGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                        const std::vector<AddressPtr> &workspace,
                                                        const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  std::cout << "Start cuda_stream\n";
  cuda_stream_ = reinterpret_cast<cudaStream_t>(stream_ptr);
  std::cout << "End cuda_stream\n";
  T *x_1 = GetDeviceAddress<T>(inputs, kInput1Index);
  T *x_2 = GetDeviceAddress<T>(inputs, kInput2Index);
  int64_t *y_indices = GetDeviceAddress<int64_t>(outputs, ky_indicesIndex);
  T *y_values = GetDeviceAddress<T>(outputs, ky_valuesIndex);
  int64_t *y_shape = GetDeviceAddress<int64_t>(outputs, ky_shapeIndex);
  T *intermediate_res = GetDeviceAddress<T>(workspace, kintermediateResIndex);
  int64_t *group_indices_d = GetDeviceAddress<int64_t>(workspace, kgroupIndicesIndex);
  size_t *shapes_d = GetDeviceAddress<size_t>(workspace, kshapeIndex);
  T *input1work_d = GetDeviceAddress<T>(workspace, kInput1Work);
  T *input2work_d = GetDeviceAddress<T>(workspace, kInput2Work);
  groupshape_ = x_1_size_ / x_1_last_dim_;

 
  T input1work_h[9];
  T input2work_h[9];


  std::cout << "Start shape copy\n";

  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemsetAsync(y_indices, static_cast<int64_t>(0), outputs.at(ky_indicesIndex)->size, cuda_stream_),
    "For DenseToDenseSetOperation, failed to cudaMemset.");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemsetAsync(y_values, static_cast<T>(0), outputs.at(ky_valuesIndex)->size, cuda_stream_),
    "For DenseToDenseSetOperation, failed to cudaMemset.");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemsetAsync(y_shape, static_cast<int64_t>(0), outputs.at(ky_shapeIndex)->size, cuda_stream_),
    "For DenseToDenseSetOperation, failed to cudaMemset.");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemsetAsync(intermediate_res, static_cast<T>(0), workspace.at(kintermediateResIndex)->size, cuda_stream_),
    "For DenseToDenseSetOperation, failed to cudaMemset.");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemsetAsync(group_indices_d, static_cast<int64_t>(0), workspace.at(kgroupIndicesIndex)->size, cuda_stream_),
    "For DenseToDenseSetOperation, failed to cudaMemset.");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemsetAsync(shapes_d, static_cast<size_t>(0), workspace.at(kshapeIndex)->size, cuda_stream_),
    "For DenseToDenseSetOperation, failed to cudaMemset.");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemsetAsync(input1work_d, static_cast<T>(0), workspace.at(kInput1Work)->size, cuda_stream_),
    "For DenseToDenseSetOperation, failed to cudaMemset.");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemsetAsync(input2work_d, static_cast<T>(0), workspace.at(kInput2Work)->size, cuda_stream_),
    "For DenseToDenseSetOperation, failed to cudaMemset.");
  cudaMemcpy(shapes_d, x_1_shape_.data(), x_1_shape_.size() * sizeof(size_t), cudaMemcpyHostToDevice);
  // CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
  //   cudaMemcpyAsync(shapes_d, x_1_shape_.data(), x_1_shape_.size() * sizeof(size_t), cudaMemcpyHostToDevice,
  //                   cuda_stream_),
  //   "cuda memcpy failed!");
  // CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
  //   cudaMemcpyAsync(input1work_d, x_1, x_1_size_ * sizeof(T), cudaMemcpyDeviceToDevice,
  //                   cuda_stream_),
  //   "cuda memcpy failed!");
  // CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
  //   cudaMemcpyAsync(input2work_d, x_2, x_2_size_ * sizeof(T), cudaMemcpyDeviceToDevice,
  //                   cuda_stream_),
  //   "cuda memcpy failed!");
  std::cout << "end shape copy\n";

  cudaMemcpy(input1work_h, x_1, x_1_size_ * sizeof(T), cudaMemcpyDeviceToHost);
  cudaMemcpy(input2work_h, x_2, x_2_size_ * sizeof(T), cudaMemcpyDeviceToHost);

  // CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
  //   cudaMemcpyAsync(input1work_h, input1work_d, x_1_size_ * sizeof(T), cudaMemcpyDeviceToHost,
  //                   reinterpret_cast<cudaStream_t>(cuda_stream_)),
  //   "cuda memcpy failed!");

  // CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
  //   cudaMemcpyAsync(input2work_h, input2work_d, x_2_size_ * sizeof(T), cudaMemcpyDeviceToHost,
  //                   reinterpret_cast<cudaStream_t>(cuda_stream_)),
  //   "cuda memcpy failed!");

  std::cout << "\ninput1work_h:\n";
  for (int i = 0; i < 9; i++) {
    std::cout << input1work_h[i] << ' ';
  }

  std::cout << "\ninput2work_h:\n";
  for (int i = 0; i < 9; i++) {
    std::cout << input2work_h[i] << ' ';
  }


  size_t set_operation = 0;
  if (set_operation_ == "a-b") {
    set_operation = kSeta_b;
  } else if (set_operation_ == "b-a") {
    set_operation = kSetb_a;
  } else if (set_operation_ == "intersection") {
    set_operation = kSetintersection;
  } else if (set_operation_ == "union") {
    set_operation = kSetunion;
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "," << set_operation_ << " is an invalid set_operation.";
  }
  std::cout << "\nStart CalDenseToDenseSetOperation\n";
  std::cout << "cuda_stream_:" << cuda_stream_ << "\n";

  output_length_ = CalDenseToDenseSetOperation(x_1, x_2, input1work_d, input2work_d, x_1_size_, x_2_size_, y_indices, y_values, y_shape, groupshape_,
                                               intermediate_res, set_operation, group_indices_d, shapes_d,
                                               x_1_last_dim_, x_2_last_dim_, dims_number_, device_id_, cuda_stream_);
  std::cout << "output_length_: " << output_length_<< "\n";
  std::cout << "end CalDenseToDenseSetOperation\n";
  return true;
}

std::vector<std::pair<KernelAttr, DenseToDenseSetOperationGpuKernelMod::DenseToDenseSetOperationLaunchFunc>>
  DenseToDenseSetOperationGpuKernelMod::func_list_ = {{KernelAttr()
                                                         .AddInputAttr(kNumberTypeInt8)
                                                         .AddInputAttr(kNumberTypeInt8)
                                                         .AddOutputAttr(kNumberTypeInt64)
                                                         .AddOutputAttr(kNumberTypeInt8)
                                                         .AddOutputAttr(kNumberTypeInt64),
                                                       &DenseToDenseSetOperationGpuKernelMod::LaunchKernel<int8_t>},
                                                      {KernelAttr()
                                                         .AddInputAttr(kNumberTypeInt16)
                                                         .AddInputAttr(kNumberTypeInt16)
                                                         .AddOutputAttr(kNumberTypeInt64)
                                                         .AddOutputAttr(kNumberTypeInt16)
                                                         .AddOutputAttr(kNumberTypeInt64),
                                                       &DenseToDenseSetOperationGpuKernelMod::LaunchKernel<int16_t>},
                                                      {KernelAttr()
                                                         .AddInputAttr(kNumberTypeInt32)
                                                         .AddInputAttr(kNumberTypeInt32)
                                                         .AddOutputAttr(kNumberTypeInt64)
                                                         .AddOutputAttr(kNumberTypeInt32)
                                                         .AddOutputAttr(kNumberTypeInt64),
                                                       &DenseToDenseSetOperationGpuKernelMod::LaunchKernel<int32_t>},
                                                      {KernelAttr()
                                                         .AddInputAttr(kNumberTypeInt64)
                                                         .AddInputAttr(kNumberTypeInt64)
                                                         .AddOutputAttr(kNumberTypeInt64)
                                                         .AddOutputAttr(kNumberTypeInt64)
                                                         .AddOutputAttr(kNumberTypeInt64),
                                                       &DenseToDenseSetOperationGpuKernelMod::LaunchKernel<int64_t>},
                                                      {KernelAttr()
                                                         .AddInputAttr(kNumberTypeUInt8)
                                                         .AddInputAttr(kNumberTypeUInt8)
                                                         .AddOutputAttr(kNumberTypeInt64)
                                                         .AddOutputAttr(kNumberTypeUInt8)
                                                         .AddOutputAttr(kNumberTypeInt64),
                                                       &DenseToDenseSetOperationGpuKernelMod::LaunchKernel<uint8_t>},
                                                      {KernelAttr()
                                                         .AddInputAttr(kNumberTypeUInt16)
                                                         .AddInputAttr(kNumberTypeUInt16)
                                                         .AddOutputAttr(kNumberTypeInt64)
                                                         .AddOutputAttr(kNumberTypeUInt16)
                                                         .AddOutputAttr(kNumberTypeInt64),
                                                       &DenseToDenseSetOperationGpuKernelMod::LaunchKernel<uint16_t>}};

std::vector<KernelAttr> DenseToDenseSetOperationGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(
    func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
    [](const std::pair<KernelAttr, DenseToDenseSetOperationLaunchFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, DenseToDenseSetOperation, DenseToDenseSetOperationGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
