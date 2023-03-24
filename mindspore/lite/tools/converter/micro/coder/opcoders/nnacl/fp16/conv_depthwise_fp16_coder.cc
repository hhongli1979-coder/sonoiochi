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

#include "coder/opcoders/nnacl/fp16/conv_depthwise_fp16_coder.h"
#include <string>
#include "coder/opcoders/parallel.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "base/float16.h"

namespace mindspore::lite::micro::nnacl {
int ConvolutionDepthwiseFP16Coder::Prepare(CoderContext *const context) {
  if (input_tensor_->data_type() != kNumberTypeFloat16) {
    MS_LOG(ERROR) << "Tensor data type is invalid";
    return lite::RET_INPUT_PARAM_INVALID;
  }
  return ConvolutionDepthwiseFP32Coder::Prepare(context);
}

int ConvolutionDepthwiseFP16Coder::InitWeightBias(CoderContext *const context) {
  NNaclFp32Serializer init_code;
  // init weight
  int channel = filter_tensor_->Batch();
  int kernel_h = filter_tensor_->Height();
  int kernel_w = filter_tensor_->Width();
  size_t pack_weight_size = channel * kernel_h * kernel_w * DataTypeSize(data_type_);
  packed_weight_ = allocator_->Malloc(data_type_, kOnlineSize, kOnlinePackWeight);
  MS_CHECK_PTR(packed_weight_);
  std::string ori_weight_addr = allocator_->GetRuntimeAddr(filter_tensor_);
  size_t w_buf_size = 0;
  w_buf_size += pack_weight_size;
  auto packed_weight_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(static_cast<float16 *>(packed_weight_));
  init_code.CodeBufferOffsetExpression(packed_weight_, context->weight_name(), context->weight_offset_name(),
                                       context->weight_size_name(), pack_weight_size);
  init_code.CodeFunction("PackNCHWToNHWCFp16", ori_weight_addr, packed_weight_str, 1, kernel_h * kernel_w,
                         filter_tensor_->Batch(), 0, 0);

  // init bias
  auto bias_size = static_cast<size_t>(channel * DataTypeSize(data_type_));
  if (input_tensors_.size() == kInputSize2) {
    bias_ =
      allocator_->Malloc(data_type_, kOnlineSize, kOnlinePackWeight, bias_tensor_->tensor_name() + "_online_pack");
    MS_CHECK_PTR(bias_);
    init_code.CodeBufferOffsetExpression(bias_, context->weight_name(), context->weight_offset_name(),
                                         context->weight_size_name(), bias_size);
    w_buf_size += bias_size;
    auto bias_data_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(bias_);
    std::string bias_tensor_str = allocator_->GetRuntimeAddr(bias_tensor_);
    init_code.CodeFunction("memcpy", bias_data_str, bias_tensor_str, bias_tensor_->Size());
  } else {
    bias_ = allocator_->Malloc(data_type_, kOnlineSize, kOnlinePackWeight, node_->name_ + "_bias_online_pack");
    MS_CHECK_PTR(bias_);
    init_code.CodeFunction("memset", bias_, 0, bias_size);
  }

  context->AppendInitWeightSizeCode(w_buf_size);
  context->AppendInitCode(init_code.str());
  return RET_OK;
}

void ConvolutionDepthwiseFP16Coder::CollectFilesForFunc(CoderContext *const context) {
  if (target_ == kARM64) {
    Collect(context, {}, {},
            {
              "ConvDwFp16Center.S",
              "ConvDwFp16Border.S",
              "DeconvDwFp16Center.S",
              "DeconvDwFp16Border.S",
              "ConvDwFp16Row.S",
            });
  }
  Collect(context,
          {
            "nnacl/fp16/conv_depthwise_fp16.h",
            "nnacl/fp16/pack_fp16.h",
            "nnacl/fp16/activation_fp16.h",
          },
          {
            "conv_depthwise_fp16.c",
            "pack_fp16.c",
            "activation_fp16.c",
          },
          {});
}

int ConvolutionDepthwiseFP16Coder::DoCode(CoderContext *const context) {
  MS_CHECK_TRUE(conv_param_->input_channel_ == conv_param_->output_channel_,
                "Only support input channel equals output channel.");
  CollectFilesForFunc(context);

  nnacl::NNaclFp32Serializer code;
  // call the op function
  code.CodeStruct("conv_parameter", *conv_param_);
  auto input_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(input_tensor_);
  auto output_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(output_tensor_);
  auto packed_weight_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(static_cast<float16 *>(packed_weight_));
  auto bias_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(bias_);
  code.CodeFunction("ConvDwFp16", output_str, input_str, packed_weight_str, bias_str, "&conv_parameter",
                    kDefaultTaskId);
  context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro::nnacl
