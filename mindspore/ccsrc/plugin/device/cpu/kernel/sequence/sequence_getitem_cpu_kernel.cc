/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/sequence/sequence_getitem_cpu_kernel.h"
#include <algorithm>
#include <functional>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "include/common/thread_pool.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr int kInputsNum = 2;
constexpr int kOutputsNum = 1;
bool IsRealShape(const abstract::BaseShapePtr &base_shape) {
  MS_EXCEPTION_IF_NULL(base_shape);
  if(base_shape->isa<abstract::NoShape>()){
    return true;
  } else if(base_shape->isa<abstract::TensorShape>()) {
    const auto &tensor_shape = base_shape->cast<abstract::TensorShapePtr>();
    MS_EXCEPTION_IF_NULL(tensor_shape);    
    if (std::any_of(tensor_shape->GetShapeVector().begin(), tensor_shape->GetShapeVector().end(), [](int64_t dim) { return dim < 0; })) {
      return false;
    }
    return true;
  } else if(base_shape->isa<abstract::DynamicSequenceShape>()){
    return false;
  } else if(base_shape->isa<abstract::SequenceShape>()) {
    const auto &sequence_shape = base_shape->cast<abstract::SequenceShapePtr>();
    MS_EXCEPTION_IF_NULL(sequence_shape);
    for(size_t i = 0; i<sequence_shape->size();++i) {
      if(!IsRealShape(sequence_shape->shape()[i])){
        return false;
      }
    }
    return true;
  } else {
    MS_LOG(EXCEPTION)<<"Invalid shape:"<<base_shape->ToString();
  }
}

size_t GetShapeSize(const abstract::BaseShapePtr &base_shape) {
  MS_EXCEPTION_IF_NULL(base_shape);
  if(base_shape->isa<abstract::NoShape>()){
    return 1;
  } else if(base_shape->isa<abstract::TensorShape>()) {
    const auto &tensor_shape = base_shape->cast<abstract::TensorShapePtr>();
    MS_EXCEPTION_IF_NULL(tensor_shape);    
    return SizeOf(tensor_shape->GetShapeVector());
  } else if(base_shape->isa<abstract::SequenceShape>()) {
    const auto &sequence_shape = base_shape->cast<abstract::SequenceShapePtr>();
    MS_EXCEPTION_IF_NULL(sequence_shape);
    return std::accumulate(sequence_shape->shape().begin(), sequence_shape->shape().end(), static_cast<size_t>(0), 
    [](size_t size, const abstract::BaseShapePtr &shape){ return size + GetShapeSize(shape); });
  } else {
    MS_LOG(EXCEPTION)<<"Invalid shape:"<<base_shape->ToString();
  }
}
}  // namespace
bool SequenceGetItemCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                       const std::vector<KernelTensor *> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputsNum, kernel_name_);
  return MatchKernelFunc(kernel_name_, inputs, outputs);
}

int SequenceGetItemCpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                        const std::vector<KernelTensor *> &outputs) {
  output_size_list_.clear();
  if(inputs.empty() || inputs[0] == nullptr || outputs.empty() || outputs[0] == nullptr) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << " the input or output is invalid, input size:"<< inputs.size()
    << " output size:" << outputs.size();
  }
  const auto &output_shape = outputs[0]->GetShape();
  MS_EXCEPTION_IF_NULL(output_shape);
  MS_LOG(WARNING)<<"Input shape:"<<inputs[0]->GetShape()->ToString()<<" output shape:"<<output_shape->ToString();
  if (!IsRealShape(output_shape)) {
    return KRET_UNKNOWN_OUT_SHAPE;
  }
  (void)output_size_list_.emplace_back(GetShapeSize(output_shape) * GetTypeByte(TypeIdToType(outputs[0]->dtype_id())));
  return KRET_OK;
}

template <typename T>
bool SequenceGetItemCpuKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs,
                                               const std::vector<KernelTensor *> &,
                                               const std::vector<KernelTensor *> &outputs) {
  const auto input_addr = GetDeviceAddress<T>(inputs, 0);
  MS_EXCEPTION_IF_NULL(input_addr);
  auto index = *(GetDeviceAddress<int64_t>(inputs, 1));
  auto output_addr = GetDeviceAddress<T>(outputs, 0);
  MS_EXCEPTION_IF_NULL(output_addr);
  const auto &input_shape = inputs[0]->GetShape();
  MS_EXCEPTION_IF_NULL(input_shape);
  if (!input_shape->isa<abstract::SequenceShape>()) {
    MS_LOG(ERROR)<<"Invalid input shape:"<<input_shape->ToString()<<" for 'RealSequenceGetItem.'";
    return false;
  }
  const auto &sequence_shape = input_shape->cast<abstract::SequenceShapePtr>();
  MS_EXCEPTION_IF_NULL(sequence_shape);
  auto len = static_cast<int64_t>(sequence_shape->size());
  if (index >= len || index < -len) {
    MS_EXCEPTION(ValueError) << "Index is out of range: " << -len << " <= index < " << len << ", but got " << index
                             << ".";
  }
  if (index < 0) {
    index += len;
  }
  size_t offset = std::accumulate(sequence_shape->shape().begin(), sequence_shape->shape().begin() + index, static_cast<size_t>(0), 
    [](size_t size, const abstract::BaseShapePtr &shape){ return size + GetShapeSize(shape); });
  MS_LOG(WARNING)<<"offset:"<<offset<<" output size:"<<output_size_list_;


  auto output_size = output_size_list_[0];
  auto cp_ret = memcpy_s(output_addr, output_size, input_addr + offset, output_size);
  if (cp_ret != EOK) {
    MS_LOG(ERROR) << "For " << kernel_name_ << ", memcpy error, errorno: " << cp_ret;
    return false;
  }
  return true;
}

const std::vector<std::pair<KernelAttr, SequenceGetItemCpuKernelMod::KernelRunFunc>>
  &SequenceGetItemCpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, SequenceGetItemCpuKernelMod::KernelRunFunc>> func_list = {
    {KernelAttr()
       .AddInputAttr(kObjectTypeTuple, kNumberTypeFloat32)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat32),
     &SequenceGetItemCpuKernelMod::LaunchKernel<float>},
    {KernelAttr()
       .AddInputAttr(kObjectTypeTuple, kNumberTypeFloat64)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat64),
     &SequenceGetItemCpuKernelMod::LaunchKernel<double>},
    {KernelAttr()
       .AddInputAttr(kObjectTypeTuple, kNumberTypeInt32)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt32),
     &SequenceGetItemCpuKernelMod::LaunchKernel<int>},
    {KernelAttr()
       .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64),
     &SequenceGetItemCpuKernelMod::LaunchKernel<int64_t>},
    {KernelAttr()
       .AddInputAttr(kObjectTypeTuple, kNumberTypeFloat32)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddOutputAttr(kObjectTypeNumber, kNumberTypeFloat32),
     &SequenceGetItemCpuKernelMod::LaunchKernel<float>},
    {KernelAttr()
       .AddInputAttr(kObjectTypeTuple, kNumberTypeFloat64)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddOutputAttr(kObjectTypeNumber, kNumberTypeFloat64),
     &SequenceGetItemCpuKernelMod::LaunchKernel<double>},
    {KernelAttr()
       .AddInputAttr(kObjectTypeTuple, kNumberTypeInt32)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddOutputAttr(kObjectTypeNumber, kNumberTypeInt32),
     &SequenceGetItemCpuKernelMod::LaunchKernel<int>},
    {KernelAttr()
       .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddOutputAttr(kObjectTypeNumber, kNumberTypeInt64),
     &SequenceGetItemCpuKernelMod::LaunchKernel<int64_t>},
    {KernelAttr()
       .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt64),
     &SequenceGetItemCpuKernelMod::LaunchKernel<int64_t>}};
  return func_list;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, RealTupleGetItem, SequenceGetItemCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
