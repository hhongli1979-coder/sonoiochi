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

#include "coder/opcoders/nnacl/fp16/transpose_fp16_coder.h"
#include <vector>
#include <unordered_set>
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"
#include "coder/utils/coder_utils.h"

using mindspore::schema::PrimitiveType_Transpose;
namespace mindspore::lite::micro::nnacl {
int TransposeFp16Coder::Prepare(CoderContext *const context) {
  if (input_tensor_->data_type() != kNumberTypeFloat16) {
    MS_LOG(INFO) << "Input tensor data type is invalid";
    return RET_INPUT_PARAM_INVALID;
  }
  thread_num_ = 1;
  if (param_->perm_size_ > INT32_MAX) {
    return RET_PARAM_INVALID;
  }
  return TransposeFp32Coder::Prepare(context);
}

int TransposeFp16Coder::ReSize(CoderContext *const context) { return TransposeFp32Coder::ReSize(context); }

int TransposeFp16Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl/transpose_parameter.h",
            "nnacl/errorcode.h",
            "nnacl/fp16/transpose_fp16.h",
          },
          {
            "transpose_fp16.c",
          });

  if (!is_valid_) {
    return CopyInputToOutput(context);
  }
  NNaclFp32Serializer code;
  auto out_shape = output_tensor_->shape();
  dims_ = static_cast<int>(out_shape.size());
  code.CodeArray("output_shape", out_shape.data(), dims_, true);
  code.CodeStruct("trans_param", *param_);
  std::string input_str = GetTensorAddr(input_tensor_, dynamic_mem_manager_, allocator_);
  std::string output_str = GetTensorAddr(output_tensor_, dynamic_mem_manager_, allocator_);
  if (param_->num_axes_ > DIMENSION_6D) {
    code.CodeFunction("TransposeDimsFp16", input_str, output_str, "output_shape", "trans_param.perm_",
                      "trans_param.strides_", "trans_param.out_strides_", "trans_param.num_axes_", kDefaultTaskId,
                      kDefaultThreadNum);
  } else {
    code.CodeFunction("DoTransposeFp16", input_str, output_str, "output_shape", "trans_param.perm_",
                      "trans_param.strides_", "trans_param.out_strides_", "trans_param.data_num_",
                      "trans_param.num_axes_");
  }
  context->AppendCode(code.str());
  return RET_OK;
}

int TransposeFp16Coder::CopyInputToOutput(CoderContext *const context) {
  NNaclFp32Serializer code;
  CHECK_NULL_RETURN(input_tensor_->data());
  CHECK_NULL_RETURN(output_tensor_->data());
  MS_CHECK_FALSE(input_tensor_->Size() == 0, RET_ERROR);
  std::string input_str = GetTensorAddr(input_tensor_, dynamic_mem_manager_, allocator_);
  std::string output_str = GetTensorAddr(output_tensor_, dynamic_mem_manager_, allocator_);
  if (input_tensor_->data() != output_tensor_->data()) {
    code.CodeFunction("memcpy", output_str, input_str, input_tensor_->Size());
    context->AppendCode(code.str());
  }
  return RET_OK;
}

REG_OPERATOR_CODER(kARM32, kNumberTypeFloat16, PrimitiveType_Transpose, CPUOpCoderCreator<TransposeFp16Coder>)
REG_OPERATOR_CODER(kARM64, kNumberTypeFloat16, PrimitiveType_Transpose, CPUOpCoderCreator<TransposeFp16Coder>)
}  // namespace mindspore::lite::micro::nnacl
