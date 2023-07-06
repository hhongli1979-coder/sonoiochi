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

#include "coder/opcoders/nnacl/fp32/cast_fp32_coder.h"
#include <cmath>
#include "nnacl/op_base.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/opcoders/parallel.h"

using mindspore::schema::PrimitiveType_Cast;

namespace mindspore::lite::micro::nnacl {
int CastFP32Coder::Prepare(CoderContext *context) {
  cast_struct_.data_num_ = input_tensor_->ElementsNum();
  if (cast_struct_.data_num_ == 0) {
    return RET_OK;
  }
  parameter_->thread_num_ = MSMIN(parameter_->thread_num_, static_cast<int>(cast_struct_.data_num_));
  cast_struct_.stride_ = UP_DIV(cast_struct_.data_num_, parameter_->thread_num_);
  return RET_OK;
}

int CastFP32Coder::DoCode(CoderContext *ctx) {
  nnacl::NNaclFp32Serializer code;
  MS_CHECK_INT_MUL_NOT_OVERFLOW(kDefaultTaskId, cast_struct_.stride_, RET_ERROR);
  int data_num = MSMIN(cast_struct_.stride_, cast_struct_.data_num_ - kDefaultTaskId * cast_struct_.stride_);
  if (data_num <= 0) {
    return RET_OK;
  }
  auto offset = kDefaultTaskId * cast_struct_.stride_;
  auto input_data_type = input_tensor_->data_type();
  auto output_data_type = output_tensor_->data_type();
  if (input_data_type == output_data_type) {
    auto datalen = DataTypeSize(input_data_type);
    auto input_str =
      MemoryAllocator::GetInstance()->GetRuntimeAddr(input_tensor_) + "+" + std::to_string(offset * datalen);
    auto output_str =
      MemoryAllocator::GetInstance()->GetRuntimeAddr(output_tensor_) + "+" + std::to_string(offset * datalen);
    code.CodeFunction("memcpy", output_str, input_str, data_num * datalen);
    ctx->AppendCode(code.str());
    return RET_OK;
  }

  Collect(ctx,
          {
            "nnacl/kernel/cast.h",
          },
          {
            "cast.c",
          });
  if (output_data_type == kNumberTypeFloat32) {
    if (!support_parallel_) {
      code.CodeFunction("CastToFp32", input_tensor_, output_tensor_, offset, data_num);
    } else {
      Collect(ctx, {"wrapper/fp32/cast_fp32_wrapper.h"}, {"cast_fp32_wrapper.c"});
      code.CodeBaseStruct("CastArgs", kRunArgs, input_tensor_, output_tensor_, offset, data_num);
      code.CodeFunction(kParallelLaunch, "DoCastToFp32", kRunArgsAddr, gThreadNum);
    }
  } else if (output_data_type == kNumberTypeFloat16) {
    if (!support_parallel_) {
      code.CodeFunction("CastToFp16", input_tensor_, output_tensor_, offset, data_num);
    } else {
      Collect(ctx, {"wrapper/fp32/cast_fp32_wrapper.h"}, {"cast_fp32_wrapper.c"});
      code.CodeBaseStruct("CastArgs", kRunArgs, input_tensor_, output_tensor_, offset, data_num);
      code.CodeFunction(kParallelLaunch, "DoCastToFp16", kRunArgsAddr, gThreadNum);
    }
  } else {
    if (!support_parallel_) {
      code.CodeFunction("CastToOthers", input_tensor_, output_tensor_, offset, data_num);
    } else {
      Collect(ctx, {"wrapper/fp32/cast_fp32_wrapper.h"}, {"cast_fp32_wrapper.c"});
      code.CodeBaseStruct("CastArgs", kRunArgs, input_tensor_, output_tensor_, offset, data_num);
      code.CodeFunction(kParallelLaunch, "DoCCastToOthers", kRunArgsAddr, gThreadNum);
    }
  }
  ctx->AppendCode(code.str());
  return RET_OK;
}
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Cast, CPUOpCoderCreator<CastFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeUInt8, PrimitiveType_Cast, CPUOpCoderCreator<CastFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_Cast, CPUOpCoderCreator<CastFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt64, PrimitiveType_Cast, CPUOpCoderCreator<CastFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeBool, PrimitiveType_Cast, CPUOpCoderCreator<CastFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
