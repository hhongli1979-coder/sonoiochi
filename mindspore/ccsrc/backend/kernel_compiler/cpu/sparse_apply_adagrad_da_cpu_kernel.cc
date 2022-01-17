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

#include "backend/kernel_compiler/cpu/sparse_apply_adagrad_da_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kSparseApplyAdagradDAInputsNum = 9;
constexpr size_t kSparseApplyAdagradDAOutputsNum = 1;
}  // namespace

template <typename I, typename T>
void SparseApplyAdagradDACPUKernel<I, T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  const int Var_no = 0, Ga_no = 1, GS_NO = 2, GRAD_NO = 3, INDICES_NO = 4, LR_NO = 5, L1_NO = 6, L2_NO = 7,
            GLOBAL_STEP_NO = 8;
  std::vector<size_t> var_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, Var_no);
  std::vector<size_t> gradient_accumulator_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, Ga_no);
  std::vector<size_t> gradient_squared_accumulator_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, GS_NO);
  std::vector<size_t> grad_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, GRAD_NO);
  std::vector<size_t> indices_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, INDICES_NO);
  std::vector<size_t> lr_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, LR_NO);
  std::vector<size_t> l1_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, L1_NO);
  std::vector<size_t> l2_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, L2_NO);
  std::vector<size_t> global_step_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, GLOBAL_STEP_NO);
  if (var_shape.empty()) {
    MS_LOG(EXCEPTION) << "var must be at least 1D.";
  } else {
    var_first_dim_size_ = var_shape[0];
  }
  if (!IsSameShape(var_shape, gradient_accumulator_shape)) {
    MS_LOG(EXCEPTION) << "var and gradient accumulator should have the same shape.";
  }
  if (!IsSameShape(var_shape, gradient_squared_accumulator_shape)) {
    MS_LOG(EXCEPTION) << "var and gradient squared_accumulator shape should have the same shape.";
  }
  if (var_shape.size() != grad_shape.size()) {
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
  if (!l1_shape.empty()) {
    MS_LOG(EXCEPTION) << "l1 is not a scalar.";
  }
  if (!l2_shape.empty()) {
    MS_LOG(EXCEPTION) << "l2 is not a scalar.";
  }
  if (!global_step_shape.empty()) {
    MS_LOG(EXCEPTION) << "global step is not a scalar.";
  }
}

template <typename I, typename T>
bool SparseApplyAdagradDACPUKernel<I, T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                                 const std::vector<kernel::AddressPtr> & /* workspace */,
                                                 const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kSparseApplyAdagradDAInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kSparseApplyAdagradDAOutputsNum, kernel_name_);

  auto var = reinterpret_cast<T *>(inputs[0]->addr);
  auto ga = reinterpret_cast<T *>(inputs[1]->addr);
  auto da = reinterpret_cast<T *>(inputs[2]->addr);
  auto g = reinterpret_cast<T *>(inputs[3]->addr);
  auto indices = reinterpret_cast<I *>(inputs[4]->addr);
  auto lr_scalar = reinterpret_cast<T *>(inputs[5]->addr)[0];
  auto l1_scalar = reinterpret_cast<T *>(inputs[6]->addr)[0];
  auto l2_scalar = reinterpret_cast<T *>(inputs[7]->addr)[0];
  int64_t global_step_scalar_int64 = reinterpret_cast<int64_t *>(inputs[8]->addr)[0];
  T global_step_scalar = static_cast<T>(global_step_scalar_int64);
  auto output = reinterpret_cast<T *>(outputs[0]->addr);

  auto gs_lr = global_step_scalar * lr_scalar;
  for (size_t i = 0; i < indices_size_; ++i) {
    I index = indices[i];
    if (index < 0 || LongToSize(index) >= var_first_dim_size_) {
      MS_LOG(EXCEPTION) << "Index" << index << " in indices is out of range after unique process.";
    }
    size_t start_index = var_outer_dim_size_ * static_cast<size_t>(index);
    size_t end_index = start_index + var_outer_dim_size_;
    for (size_t j = start_index, k = var_outer_dim_size_ * i; j < end_index; ++j, ++k) {
      ga[j] = ga[j] + g[k];
      da[j] = da[j] + g[k] * g[k];
      if (l1_scalar > static_cast<T>(0.0)) {
        var[j] =
          static_cast<T>(-1.0) * (T)Sign(static_cast<double>(ga[j])) *
          (T)std::fmax(static_cast<double>(((T)std::fabs(static_cast<double>(ga[j])) / global_step_scalar) - l1_scalar),
                       static_cast<double>(0.0)) /
          (l2_scalar + (T)std::sqrt(static_cast<double>(da[j])) / gs_lr);
      } else {
        var[j] = static_cast<T>(-1.0) * (ga[j] / global_step_scalar) /
                 (l2_scalar + (T)std::sqrt(static_cast<double>(da[j])) / gs_lr);
      }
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
