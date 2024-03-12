/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include <memory>
#include "plugin/device/ascend/kernel/internal/masked_fill.h"
namespace mindspore {
namespace kernel {
internal::OpParamPtr MaskedFill::CreateOpParam(const std::vector<KernelTensor *> &inputs,
                                               const std::vector<KernelTensor *> &outputs) {
  internal::OpParamPtr param_ptr = std::make_shared<internal::OpParam>();
  internal::MaskedFillParam op_param;

  op_param.withMask = true;

  auto value_tensor = inputs.at(2);
  if (value_tensor->dtype_id() == TypeId::kNumberTypeInt32) {
    auto value = value_tensor->GetValue<int32_t>().value();
    op_param.value.emplace_back(value);
  } else if (value_tensor->dtype_id() == TypeId::kNumberTypeFloat16) {
    auto value = value_tensor->GetValue<float16>().value();
    op_param.value.emplace_back(value);
  } else {
    MS_LOG(EXCEPTION) << "For internal op 'MaskedFill', value should be int32 or float16, but get TypeId is "
                      << value_tensor->dtype_id();
  }
  param_ptr->specificParam = op_param;
  param_ptr->opId = internal::OpId::MaskedFill;
  return param_ptr;
}
void MaskedFill::SetInOutIdx() {
  inputsIdxMap_[0] = 0;
  inputsIdxMap_[1] = 1;
  outputsIdxMap_[0] = 0;
}

MS_INTERNAL_KERNEL_FACTORY_REG(MaskedFill, MaskedFill);
}  // namespace kernel
}  // namespace mindspore
