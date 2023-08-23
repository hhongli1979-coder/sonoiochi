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
#include "coder/opcoders/nnacl/fp16/concat_fp16_coder.h"
#include <string>
#include <vector>
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"
#include "coder/utils/coder_utils.h"

using mindspore::schema::PrimitiveType_Concat;

namespace mindspore::lite::micro::nnacl {
int ConcatFP16Coder::Prepare(CoderContext *const context) {
  for (size_t i = 0; i < input_tensors_.size(); ++i) {
    MS_CHECK_TRUE_MSG(input_tensors_[i]->data_type() == kNumberTypeFloat16, RET_INPUT_PARAM_INVALID,
                      "Input tensor data type need to be fp16, now is " << input_tensors_[i]->data_type());
  }
  concat_param_ = reinterpret_cast<ConcatParameter *>(parameter_);
  MS_CHECK_PTR(concat_param_);
  return RET_OK;
}

int ConcatFP16Coder::ReSize(CoderContext *const context) {
  if (dynamic_mem_manager_ != nullptr) {
    auto ret = DoInferShape();
    MS_CHECK_TRUE_MSG(ret == RET_OK, RET_ERROR, "Concat fp16 do infer shape failed!");
  }
  concat_struct_->base_.param_ = parameter_;
  concat_param_->axis_ = concat_param_->axis_ >= 0
                           ? concat_param_->axis_
                           : static_cast<int>(input_tensor_->shape().size()) + concat_param_->axis_;
  MS_CHECK_FALSE(concat_param_->axis_ < 0, RET_PARAM_INVALID);
  MS_CHECK_FALSE(concat_param_->axis_ >= static_cast<int>(input_tensor_->shape().size()), RET_PARAM_INVALID);
  auto ret = InitConcatDynamicStatus();
  NNACL_CHECK_FALSE(ret != RET_OK, ret);
  if (concat_struct_->outer_size_ == 0 || concat_struct_->inner_sizes_[input_tensors_.size()] == 0) {
    return RET_OK;
  }
  return RET_OK;
}

int ConcatFP16Coder::InitConcatDynamicStatus() {
  size_t i = 0;
  int64_t output_inner_size = 0;
  for (; i < input_tensors_.size(); i++) {
    Tensor *t = input_tensors_.at(i);
    MS_CHECK_FALSE(concat_param_->axis_ >= static_cast<int>(t->shape().size()), RET_PARAM_INVALID);
    int64_t outer_size = 1;
    for (int j = 0; j < concat_param_->axis_; ++j) {
      outer_size *= t->shape()[j];
    }
    int inner_size = DataTypeCSize(concat_struct_->data_type_);
    MS_CHECK_TRUE_RET(inner_size > 0, RET_PARAM_INVALID);

    for (size_t j = concat_param_->axis_; j < t->shape().size(); ++j) {
      MS_CHECK_INT_MUL_NOT_OVERFLOW(inner_size, t->shape()[j], RET_ERROR);
      inner_size *= t->shape()[j];
    }
    if (i == 0) {
      concat_struct_->outer_size_ = outer_size;
    } else {
      MS_CHECK_TRUE_RET(concat_struct_->outer_size_ == outer_size, RET_PARAM_INVALID);
    }
    if (inner_size == 0) {
      concat_struct_->is_with_data_[i] = false;
      concat_struct_->inner_sizes_[i] = inner_size;
      continue;
    }
    concat_struct_->is_with_data_[i] = true;
    concat_struct_->inner_sizes_[i] = inner_size;
    output_inner_size += inner_size;
  }
  concat_struct_->inner_sizes_[i] = output_inner_size;
  return RET_OK;
}

int ConcatFP16Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl/base/concat_base.h",
          },
          {
            "concat_base.c",
          });

  size_t input_num = input_tensors_.size();

  NNaclFp32Serializer code;
  code << "\t\tvoid *inputs_addr[] = {";
  for (size_t i = 0; i < input_num; ++i) {
    code << GetTensorAddr(input_tensors_.at(i), dynamic_mem_manager_, allocator_) << ", ";
  }
  code << "};\n";

  size_t i;
  for (i = 0; i < input_num; ++i) {
    code << "\t\tint shape_" << i << "[] = {";
    for (auto &shape : input_tensors_.at(i)->shape()) {
      code << shape << ", ";
    }
    code << "};\n";
  }

  code << "\t\tint shape_" << i << "[] = {";
  for (auto &shape : output_tensor_->shape()) {
    code << shape << ", ";
  }
  code << "};\n";

  code << "\t\tint *inputs_output_shape[] = {";
  for (i = 0; i <= input_num; ++i) {
    code << "shape_" << i << ", ";
  }
  code << "};\n";
  std::string output_data = GetTensorAddr(output_tensor_, dynamic_mem_manager_, allocator_);
  code.CodeFunction("Concat", "inputs_addr", input_num, axis_, "inputs_output_shape", output_tensor_->shape().size(),
                    output_data, 0, 1, sizeof(uint16_t));
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kARM32, kNumberTypeFloat16, PrimitiveType_Concat, CPUOpCoderCreator<ConcatFP16Coder>)
REG_OPERATOR_CODER(kARM64, kNumberTypeFloat16, PrimitiveType_Concat, CPUOpCoderCreator<ConcatFP16Coder>)
}  // namespace mindspore::lite::micro::nnacl
