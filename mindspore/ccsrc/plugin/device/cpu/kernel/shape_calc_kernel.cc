/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/shape_calc_kernel.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>
#include "abstract/dshape.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "ops/shape_calc.h"
#include "ops/op_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace kernel {
bool ShapeCalcCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                 const std::vector<KernelTensor *> &outputs) {
  auto functor_attr = primitive_->GetAttr(kAttrFunctor);
  MS_EXCEPTION_IF_NULL(functor_attr);
  functor_ = functor_attr->cast<ShapeCalcBaseFunctorPtr>();
  MS_EXCEPTION_IF_NULL(functor_);

  auto value_depend = GetValue<std::vector<int64_t>>(primitive_->GetAttr(ops::kAttrValueDepend));
  value_depend_.resize(inputs.size(), false);
  for (auto idx : value_depend) {
    value_depend_[idx] = true;
  }

  if (primitive_->HasAttr(kOutputRealTuple)) {
    is_dynamic_len_out_ = true;
  }

  return true;
}

int ShapeCalcCpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                  const std::vector<KernelTensor *> &outputs) {
  auto ret = KernelMod::Resize(inputs, outputs);
  if (ret != KRET_UNKNOWN_OUT_SHAPE && ret != KRET_OK) {
    return ret;
  }

  is_need_retrieve_output_shape_ = (ret == KRET_UNKNOWN_OUT_SHAPE);

  inputs_size_.clear();
  inputs_type_.clear();
  input_shapes_ = GetValue<ShapeArray>(primitive()->GetAttr(ops::kAttrInputShapesArray));
  pos_idx_ = GetValue<std::vector<std::vector<size_t>>>(primitive()->GetAttr(ops::kAttrInputPosIdx));
  MS_CHECK_VALUE(pos_idx_.size() == inputs.size(),
                 CheckAndConvertUtils::FormatCommMsg(
                   "For ShapeCalc, the number of position indices and the number of inputs must be same, but got ",
                   pos_idx_.size(), " vs ", inputs.size()));

  for (size_t i = 0; i < inputs.size(); ++i) {
    int64_t sz = 0;
    for (auto idx : pos_idx_[i]) {
      sz += std::accumulate(input_shapes_[idx].begin(), input_shapes_[idx].end(), 1, std::multiplies<int64_t>());
    }
    inputs_size_.push_back(sz);

    auto type_id = inputs[i]->dtype_id();
    if (value_depend_[i] && type_id != kNumberTypeInt32 && type_id != kNumberTypeInt64) {
      MS_LOG(EXCEPTION) << "For ShapeCalc value-depended input[" << i << "] should be int32 or int64, but got "
                        << TypeIdToString(type_id);
    }
    inputs_type_.push_back(type_id);
  }

  for (size_t i = 0; i < outputs.size(); ++i) {
    auto type_id = outputs[i]->dtype_id();
    if (type_id != kNumberTypeInt64) {
      MS_LOG(EXCEPTION) << "For ShapeCalc output should be int64, but got " << TypeIdToString(type_id);
    }
  }
  if (ret == KRET_UNKNOWN_OUT_SHAPE) {
    // It is just a temporary modification.
    // Formal modification, you need to synchronize the master branch.
    output_size_list_.clear();
    constexpr size_t kMaxDim = 8;
    for (size_t i = 0; i < outputs.size(); ++i) {
      output_size_list_.push_back(kMaxDim * sizeof(int64_t));
    }
    return KRET_OK;
  }
  return ret;
}

ShapeVector ShapeCalcCpuKernelMod::GetInt64ValueFromAddr(void *addr, size_t idx) {
  if (inputs_type_.at(idx) == kNumberTypeInt32) {
    auto input_addr = reinterpret_cast<int32_t *>(addr);
    return ShapeVector{input_addr, input_addr + inputs_size_[idx]};
  }
  auto input_addr = reinterpret_cast<int64_t *>(addr);
  return ShapeVector{input_addr, input_addr + inputs_size_[idx]};
}

bool ShapeCalcCpuKernelMod::Launch(const std::vector<kernel::KernelTensor *> &inputs,
                                   const std::vector<kernel::KernelTensor *> &,
                                   const std::vector<kernel::KernelTensor *> &outputs) {
  if (functor_ == nullptr) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', shape func pointer is nullptr";
    return false;
  }
  if (inputs.size() != inputs_size_.size() || inputs.size() != inputs_type_.size()) {
    MS_LOG(ERROR)
      << "For '" << kernel_name_
      << "', inputs address list size must be equal to inputs shape list size and inputs dtype list size, but got "
      << inputs.size() << " vs " << inputs_size_.size() << " vs " << inputs_type_.size();
    return false;
  }

  outs_shape_ = functor_->Calc(input_shapes_, pos_idx_);
  if (!is_dynamic_len_out_) {
    if (outputs.size() != outs_shape_.size()) {
      MS_LOG(ERROR) << "For '" << kernel_name_
                    << "', outputs address list size must be equal to the number of outputs of shape func, but got "
                    << outputs.size() << " vs " << outs_shape_.size();
      return false;
    }

    for (size_t i = 0; i < outputs.size(); ++i) {
      auto output_addr = reinterpret_cast<int64_t *>(outputs[i]->device_ptr());
      for (size_t j = 0; j < outs_shape_[i].size(); ++j) {
        output_addr[j] = outs_shape_[i][j];
      }
    }
  } else {
    // Dynamic length, each out should have same shape for dynamic-length-out solution in runtime.
    if (outputs.size() != 1) {
      MS_LOG(ERROR) << "For '" << kernel_name_
                    << "', dynamic length outputs address list size must be equal to 1, but got " << outputs.size();
    }

    auto output_addr = reinterpret_cast<int64_t *>(outputs[0]->device_ptr());
    size_t offset_inner = outs_shape_[0].size();
    for (size_t i = 0; i < outs_shape_.size(); ++i) {
      for (size_t j = 0; j < outs_shape_[i].size(); ++j) {
        size_t cur_offset = i * offset_inner + j;
        *(output_addr + cur_offset) = outs_shape_[i][j];
      }
    }
  }
  return true;
}

std::vector<KernelAttr> ShapeCalcCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list = {KernelAttr().AddSkipCheckAttr(true)};
  return support_list;
}

void ShapeCalcCpuKernelMod::UpdateOutputShapeAndSize(const std::vector<KernelTensor *> &inputs,
                                                     const std::vector<KernelTensor *> &outputs) {
  if (is_dynamic_len_out_) {
    if (outputs.size() != 1 || outs_shape_.empty()) {
      MS_LOG(EXCEPTION)
        << "For dynamic len out, the size of outputs should be 1 and outs shape should not be empty, but got "
        << outputs.size() << " and " << outs_shape_.empty();
    }
    abstract::BaseShapePtrList tuple_elements;
    tuple_elements.reserve(outs_shape_.size());
    for (size_t i = 0; i < outs_shape_.size(); ++i) {
      tuple_elements.push_back(std::make_shared<abstract::TensorShape>(ShapeVector{SizeToLong(outs_shape_[i].size())}));
    }
    outputs[0]->SetShape(std::make_shared<abstract::TupleShape>(tuple_elements));
    outputs[0]->set_size(outs_shape_.size() * outs_shape_[0].size() * UnitSizeInBytes(outputs[0]->dtype_id()));
  } else {
    for (size_t i = 0; i < outs_shape_.size(); ++i) {
      ShapeVector shape{static_cast<int64_t>(outs_shape_[i].size())};
      outputs[i]->SetShapeVector(shape);
      outputs[i]->set_size(outs_shape_[i].size() * UnitSizeInBytes(outputs[i]->dtype_id()));
    }
  }
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, ShapeCalc, ShapeCalcCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
