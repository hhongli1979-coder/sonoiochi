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

#include "coder/opcoders/base/reshape_dynamic_base_coder.h"
#include <string>
#include "coder/opcoders/serializers/serializer.h"
#include "include/errorcode.h"
#include "tools/common/string_util.h"

using mindspore::schema::PrimitiveType_ExpandDims;
using mindspore::schema::PrimitiveType_Flatten;
using mindspore::schema::PrimitiveType_FlattenGrad;
using mindspore::schema::PrimitiveType_Reshape;
using mindspore::schema::PrimitiveType_Squeeze;
using mindspore::schema::PrimitiveType_Unsqueeze;

namespace mindspore::lite::micro {
int ReshapeDynamicBaseCoder::Prepare(CoderContext *const context) {
  MS_CHECK_TRUE_MSG(input_tensors_.size() == C2NUM, RET_ERROR, "Reshape's input-num must be 2.");
  MS_CHECK_TRUE_MSG(input_tensors_[SECOND_INPUT]->IsConst(), RET_NOT_SUPPORT,
                    "Currently, only support the first input of reshape is non-const when shape is dynamical.");
  MS_CHECK_TRUE_MSG(input_tensors_[SECOND_INPUT]->data_type() == kNumberTypeInt32 ||
                      input_tensors_[SECOND_INPUT]->data_type() == kNumberTypeInt,
                    RET_ERROR, "The data-type of Reshape's second input must be int.");
  return RET_OK;
}

int ReshapeDynamicBaseCoder::DoCode(CoderContext *const context) {
  Serializer coder;

  int data_item_size = static_cast<int>(lite::DataTypeSize(input_tensor_->data_type()));
  auto in_shape = shape_info_container_->GetTemplateShape(input_tensor_);
  int64_t const_part = 1;
  std::string non_const_part;
  for (const auto &item : in_shape) {
    if (IsNumber(item)) {
      const_part *= std::stoi(item);
    } else {
      if (!non_const_part.empty()) {
        non_const_part += " * ";
      }
      non_const_part += item;
    }
  }
  std::string size = std::to_string(const_part * data_item_size) + " * " + non_const_part;
  std::string input_data = dynamic_mem_manager_->GetVarTensorAddr(input_tensor_);
  MS_CHECK_TRUE_MSG(!input_data.empty(), RET_ERROR, "pointer is not allocated by the allocator");
  std::string output_data = dynamic_mem_manager_->GetVarTensorAddr(output_tensor_);
  MS_CHECK_TRUE_MSG(!output_data.empty(), RET_ERROR, "pointer is not allocated by the allocator");
  coder.CodeFunction("memcpy", output_data, input_data, size);

  context->AppendCode(coder.str());
  return RET_OK;
}

REG_DYNAMIC_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Reshape,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_Reshape,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kARM64, kNumberTypeFloat16, PrimitiveType_Reshape,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kARM32, kNumberTypeFloat16, PrimitiveType_Reshape,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Flatten,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_Flatten,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Flatten,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_ExpandDims,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_ExpandDims,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kARM32, kNumberTypeFloat16, PrimitiveType_ExpandDims,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kARM64, kNumberTypeFloat16, PrimitiveType_ExpandDims,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_ExpandDims,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Squeeze,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_Squeeze,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kARM32, kNumberTypeFloat16, PrimitiveType_Squeeze,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kARM64, kNumberTypeFloat16, PrimitiveType_Squeeze,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Squeeze,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kARM32, kNumberTypeFloat16, PrimitiveType_Unsqueeze,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kARM64, kNumberTypeFloat16, PrimitiveType_Unsqueeze,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Unsqueeze,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_Unsqueeze,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
REG_DYNAMIC_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Unsqueeze,
                           CPUOpCoderCreator<ReshapeDynamicBaseCoder>)
}  // namespace mindspore::lite::micro
