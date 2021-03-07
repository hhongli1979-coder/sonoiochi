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

#include "coder/opcoders/nnacl/int8/slice_int8_coder.h"
#include <limits>
#include "coder/log.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "nnacl/base/slice_base.h"

using mindspore::schema::PrimitiveType_SliceFusion;

namespace mindspore::lite::micro::nnacl {

int SliceInt8Coder::Prepare(CoderContext *const context) {
  auto in_quant_args = input_tensor_->quant_params();
  param_->quant_arg_.in_args_.scale_ = in_quant_args.front().scale;
  param_->quant_arg_.in_args_.zp_ = in_quant_args.front().zeroPoint;

  auto out_quant_args = output_tensor_->quant_params();
  param_->quant_arg_.out_args_.scale_ = out_quant_args.front().scale;
  param_->quant_arg_.out_args_.zp_ = out_quant_args.front().zeroPoint;

  param_->quant_arg_.output_activation_max_ = std::numeric_limits<int8_t>::max();
  param_->quant_arg_.output_activation_min_ = std::numeric_limits<int8_t>::min();
  return RET_OK;
}

int SliceInt8Coder::ReSize() {
  Tensor *in_tensor = input_tensors_.at(0);
  Tensor *begin_tensor = input_tensors_.at(1);
  Tensor *size_tensor = input_tensors_.at(2);
  int input_size = static_cast<int>(in_tensor->shape().size());
  MS_CHECK_TRUE(input_size == begin_tensor->ElementsNum(), "input tensor shape is invalid");
  MS_CHECK_TRUE(input_size == size_tensor->ElementsNum(), "input tensor shape is invalid");
  MS_CHECK_TRUE(input_size <= DIMENSION_4D, "input tensor shape is invalid");
  auto begin = reinterpret_cast<int32_t *>(begin_tensor->data_c());
  auto size = reinterpret_cast<int32_t *>(size_tensor->data_c());
  param_->param_length_ = input_tensor_->shape().size();
  if (param_->param_length_ > DIMENSION_4D) {
    MS_LOG(ERROR) << "input dimension num should <= " << DIMENSION_4D;
    return RET_ERROR;
  }
  for (int i = 0; i < param_->param_length_; ++i) {
    param_->shape_[i] = input_tensor_->DimensionSize(i);
    param_->begin_[i] = begin[i];
    param_->size_[i] = size[i] < 0 ? param_->shape_[i] - param_->begin_[i] : size[i];
    param_->end_[i] = param_->begin_[i] + param_->size_[i];
  }
  if (param_->param_length_ < DIMENSION_4D) {
    PadSliceParameterTo4D(param_);
  }
  return RET_OK;
}

int SliceInt8Coder::DoCode(CoderContext *const context) {
  std::vector<std::string> headers = {"nnacl/slice_parameter.h"};
  std::vector<std::string> cFiles = {"slice_int8.c"};
  NNaclInt8Serializer code;

  code.CodeStruct("param", *param_);
  if (target_ == kARM32M) {
    code.CodeFunction("SliceInt8NoParallel", input_tensor_, output_tensor_, "&param");
  } else {
    headers.emplace_back("wrapper/int8/slice_int8_wrapper.h");
    cFiles.emplace_back("slice_int8_wrapper.c");
    code.CodeBaseStruct("SliceArgs", "args", input_tensor_, output_tensor_, "&param");
    code.CodeFunction("ParallelLaunch", "THREAD_POOL_DEFAULT", "SliceInt8Run", "&args", thread_num_s_);
  }

  Collect(context, headers, cFiles);
  context->AppendCode(code.str());

  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_SliceFusion, CPUOpCoderCreator<SliceInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
