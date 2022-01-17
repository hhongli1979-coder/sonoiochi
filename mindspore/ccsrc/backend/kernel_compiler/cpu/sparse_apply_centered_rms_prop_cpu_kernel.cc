/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "backend/kernel_compiler/cpu/sparse_apply_centered_rms_prop_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kSparseApplyCenteredRMSPropInputsNum = 10;
constexpr size_t kSparseApplyCenteredRMSPropOutputsNum = 1;
}  // namespace

template <typename I, typename T>
void SparseApplyCenteredRMSPropCPUKernel<I, T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  const int var_no = 0, mg_no = 1, ms_no = 2, mom_no = 3, lr_no = 4, rho_no = 5, momentum_no = 6, epsilon_no = 7,
            grad_no = 8, indices_no = 9;
  std::vector<size_t> var_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, var_no);
  std::vector<size_t> mg_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, mg_no);
  std::vector<size_t> ms_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, ms_no);
  std::vector<size_t> mom_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, mom_no);
  std::vector<size_t> lr_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, lr_no);
  std::vector<size_t> rho_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, rho_no);
  std::vector<size_t> momentum_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, momentum_no);
  std::vector<size_t> epsilon_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, epsilon_no);
  std::vector<size_t> grad_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, grad_no);
  std::vector<size_t> indices_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, indices_no);
  if (var_shape.empty()) {
    MS_LOG(EXCEPTION) << "var must be at least 1D.";
  } else {
    var_first_dim_size_ = var_shape[0];
  }
  if (!IsSameShape(var_shape, mg_shape)) {
    MS_LOG(EXCEPTION) << "var and mg should have the same shape.";
  }
  if (!IsSameShape(var_shape, ms_shape)) {
    MS_LOG(EXCEPTION) << "var and ms should have the same shape.";
  }
  if (!IsSameShape(var_shape, mom_shape)) {
    MS_LOG(EXCEPTION) << "var and mom should have the same shape.";
  }
  if (!IsSameShape(var_shape, grad_shape)) {
    MS_LOG(EXCEPTION) << "var and grad should have the same shape size.";
  }
  for (size_t i = 1; i < var_shape.size(); ++i) {
    if (var_shape[i] != grad_shape[i]) {
      MS_LOG(EXCEPTION) << "The shape of var and grad must equal in dimension " << i << ".";
    }
    var_outer_dim_size_ *= var_shape[i];
  }
  if (indices_shape.size() != 1) {
    MS_LOG(EXCEPTION) << "Indices must be 1D.";
  }
  indices_size_ = indices_shape[0];
  if (grad_shape[0] != indices_size_) {
    MS_LOG(EXCEPTION) << "The first dimension of grad shape must be equal to indices.";
  }
  if (!lr_shape.empty()) {
    MS_LOG(EXCEPTION) << "lr is not a scalar.";
  }
  if (!rho_shape.empty()) {
    MS_LOG(EXCEPTION) << "rho is not a scalar.";
  }
  if (!momentum_shape.empty()) {
    MS_LOG(EXCEPTION) << "momentum is not a scalar.";
  }
  if (!epsilon_shape.empty()) {
    MS_LOG(EXCEPTION) << "epsilon is not a scalar.";
  }
}

template <typename I, typename T>
bool SparseApplyCenteredRMSPropCPUKernel<I, T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                                       const std::vector<kernel::AddressPtr> & /* workspace */,
                                                       const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kSparseApplyCenteredRMSPropInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kSparseApplyCenteredRMSPropOutputsNum, kernel_name_);

  auto var = reinterpret_cast<T *>(inputs[0]->addr);
  auto mg = reinterpret_cast<T *>(inputs[1]->addr);
  auto ms = reinterpret_cast<T *>(inputs[2]->addr);
  auto mom = reinterpret_cast<T *>(inputs[3]->addr);
  auto lr_scalar = reinterpret_cast<T *>(inputs[4]->addr)[0];
  auto rho_scalar = reinterpret_cast<T *>(inputs[5]->addr)[0];
  auto momentum_scalar = reinterpret_cast<T *>(inputs[6]->addr)[0];
  auto epsilon_scalar = reinterpret_cast<T *>(inputs[7]->addr)[0];
  auto grad = reinterpret_cast<T *>(inputs[8]->addr);
  auto indices = reinterpret_cast<I *>(inputs[9]->addr);
  auto output = reinterpret_cast<T *>(outputs[0]->addr);
  for (size_t i = 0; i < indices_size_; ++i) {
    I index = indices[i];
    if (index < 0 || LongToSize(index) >= var_first_dim_size_) {
      MS_LOG(EXCEPTION) << "Index" << index << " in indices is out of range after unique process.";
    }
    size_t start_index = var_outer_dim_size_ * static_cast<size_t>(index);
    size_t end_index = start_index + var_outer_dim_size_;
    for (size_t j = start_index, k = var_outer_dim_size_ * i; j < end_index; ++j, ++k) {
      ms[j] = ms[j] * rho_scalar + grad[k] * grad[k] * (static_cast<T>(1) - rho_scalar);
      mg[j] = mg[j] * rho_scalar + grad[k] * (static_cast<T>(1) - rho_scalar);
      auto denom = ms[j] + epsilon_scalar - mg[j] * mg[j];
      mom[j] = mom[j] * momentum_scalar + (T)(1 / std::sqrt(static_cast<double>(denom))) * lr_scalar * grad[k];
      var[j] -= mom[j];
    }
  }
  size_t copy_size = var_first_dim_size_ * var_outer_dim_size_ * sizeof(T);
  auto ret = memcpy_s(output, copy_size, var, copy_size);
  if (ret != 0) {
    MS_LOG(EXCEPTION) << "memcpy_s error, errorno" << ret;
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
