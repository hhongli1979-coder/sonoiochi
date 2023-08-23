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
#include "coder/opcoders/nnacl/fp32/unsorted_segment_sum_fp32_coder.h"
#include <string>
#include <vector>
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"

using mindspore::schema::PrimitiveType_UnsortedSegmentSum;

namespace mindspore::lite::micro::nnacl {
int UnsortedSegmentSumFP32Coder::Prepare(CoderContext *const context) {
  auto input_shape = input_tensor_->shape();
  CHECK_LESS_RETURN(input_tensors_.size(), C2NUM);
  auto segment_ids_shape = input_tensors_.at(SECOND_INPUT)->shape();
  auto output_shape = output_tensor_->shape();
  unit_num_ = 1;
  input_dim1_ = 1;
  for (size_t i = 0; i < input_shape.size(); ++i) {
    unit_num_ *= input_shape[i];
    if (i >= segment_ids_shape.size()) {
      input_dim1_ *= static_cast<size_t>(input_shape[i]);
    }
  }
  output_dim0_ = output_shape[0];
  output_dim1_ = 1;
  for (size_t j = 1; j < output_shape.size(); j++) {
    output_dim1_ *= static_cast<size_t>(output_shape[j]);
  }
  return RET_OK;
}

int UnsortedSegmentSumFP32Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl/base/unsorted_segment_sum_base.h",
          },
          {
            "unsorted_segment_sum_base.c",
          });
  NNaclFp32Serializer code;
  auto indices_tensor = input_tensors_.at(SECOND_INPUT);
  code.CodeFunction("memset", output_tensor_, 0, output_tensor_->Size());
  if (input_tensor_->data_type() == kNumberTypeInt32) {
    code.CodeFunction("UnsortedSegmentSum_int_int", input_tensor_, unit_num_, input_dim1_, indices_tensor,
                      output_tensor_, output_dim0_, output_dim1_);
  } else {
    code.CodeFunction("UnsortedSegmentSum_float_int", input_tensor_, unit_num_, input_dim1_, indices_tensor,
                      output_tensor_, output_dim0_, output_dim1_);
  }
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_UnsortedSegmentSum,
                   CPUOpCoderCreator<UnsortedSegmentSumFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
