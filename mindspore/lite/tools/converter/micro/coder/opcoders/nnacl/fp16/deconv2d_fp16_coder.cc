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
#include "coder/opcoders/nnacl/fp16/deconv2d_fp16_coder.h"
#include <memory>
#include <string>
#include <vector>
#include "coder/opcoders/file_collector.h"
#include "coder/log.h"
#include "src/common/version_manager.h"
#include "coder/opcoders/nnacl/dequant/de_quant.h"
#include "coder/opcoders/parallel.h"

using mindspore::schema::PrimitiveType_Conv2dTransposeFusion;

namespace mindspore::lite::micro::nnacl {
int DeConvolutionFP16Coder::DataTypeLen() { return sizeof(uint16_t); }

int DeConvolutionFP32Coder::InitRunBuf() {
  pack_output_size_ = UP_ROUND(conv_param_->output_channel_, C8NUM) * output_plane_ * DataTypeLen();
  packed_output_ = allocator_->Malloc(kNumberTypeFloat16, pack_output_size_, kWorkspace);
  MS_CHECK_PTR(packed_output_);

  tmp_buffer_size_ = matmul_param_.row_16_ * matmul_param_.col_8_ * DataTypeLen();
  pack_input_size_ = matmul_param_.row_16_ * matmul_param_.deep_ * DataTypeLen();
  tmp_buffer_ = allocator_->Malloc(kNumberTypeFloat16, tmp_buffer_size_, kWorkspace);
  MS_CHECK_PTR(tmp_buffer_);
  packed_input_ = allocator_->Malloc(kNumberTypeFloat16, pack_input_size_, kWorkspace);
  MS_CHECK_PTR(packed_input_);
  return RET_OK;
}

int DeConvolutionFP16Coder::InitWeightBias(CoderContext *const context) {
  int kernel_h = filter_tensor_->Height();
  int kernel_w = filter_tensor_->Width();
  int in_channel = filter_tensor_->Batch();
  int out_channel = filter_tensor_->Channel();

  bias_data_size_ = UP_ROUND(out_channel, C8NUM) * DataTypeLen();
  packed_bias_ = allocator_->Malloc(kNumberTypeFloat16, kOnlineSize, kOnlinePackWeight);
  MS_CHECK_PTR(packed_bias_);

  int kernel_plane = kernel_h * kernel_w;
  int pack_weight_size = in_channel * kernel_plane;
  pack_weight_size_ = pack_weight_size * UP_ROUND(out_channel, C8NUM) * DataTypeLen();
  packed_weight_ = allocator_->Malloc(kNumberTypeFloat16, kOnlineSize, kOnlinePackWeight);
  MS_CHECK_PTR(packed_weight_);

  NNaclFp32Serializer init_code;
  size_t w_buf_size = 0;
  auto packed_bias_str = "(float16_t *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(packed_bias_);
  init_code.CodeBufferOffsetExpression(packed_bias_, context->weight_name(), context->weight_offset_name(),
                                       context->weight_size_name(), bias_data_size_);
  init_code.CodeFunction("memcpy", packed_bias_str, bias_tensor_, out_channel * sizeof(float));
  w_buf_size += bias_data_size_;

  auto packed_weight_str = "(float16_t *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(packed_weight_);
  init_code.CodeBufferOffsetExpression(packed_weight_, context->weight_name(), context->weight_offset_name(),
                                       context->weight_size_name(), pack_weight_size_);
  w_buf_size += pack_weight_size_;
  init_code.CodeFunction("PackNHWCToC8HWN8Fp16", filter_tensor_, packed_weight_str, in_channel, kernel_plane,
                         out_channel);

  context->AppendInitWeightSizeCode(w_buf_size);
  context->AppendInitCode(init_code.str());
  return RET_OK;
}

void DeConvolutionFP16Coder::CollectFilesForFunc(CoderContext *const context) {
  Collect(context,
          {
            "nnacl/fp16/pack_fp16.h",
            "nnacl/fp32/common_func_fp16.h",
            "nnacl/base/minimal_filtering_generator.h",
            "nnacl/fp32/matmul_fp16.h",
            "nnacl/conv_parameter.h",
            "nnacl/matmul_parameter.h",
            "nnacl/op_base.h",
          },
          {
            "common_func.c",
            "common_func_fp16.c",
            "conv_common_fp16.c",
            "matmul_fp16.c",
            "pack_fp16.c",
            "deconv_fp16.c",
            "minimal_filtering_generator.c",
          });
}

int DeConvolutionFP16Coder::DoCode(CoderContext *const context) {
  CollectFilesForFunc(context);
  CollectCommonFilesForFunc(context);
  NNaclFp32Serializer code;
  // call the op function
  auto packed_input_str = "(float16_t *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(packed_input_);
  auto packed_output_str = "(float16_t *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(packed_output_);
  auto tmp_buffer_str = "(float16_t *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(tmp_buffer_);
  code.CodeFunction("memset", packed_input_str, "0", pack_input_size_);
  code.CodeFunction("memset", packed_output_str, "0", pack_output_size_);
  code.CodeFunction("memset", tmp_buffer_str, "0", tmp_buffer_size_);
  code.CodeStruct("conv_parameter", *conv_param_);
  code.CodeStruct("matmul_parameter", matmul_param_);
  int col_8 = UP_DIV(matmul_param_.col_8_, C8NUM);
  int stride = UP_DIV(col_8, 1) * C8NUM;
  auto tmp_weight = static_cast<uint16_t *>(packed_weight_) + kDefaultTaskId * stride * matmul_param_.deep_;
  auto tmp_weight_str = "(float16_t *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(tmp_weight);
  auto tmp_buf = static_cast<uint16_t *>(tmp_buffer_) + kDefaultTaskId * stride * matmul_param_.row_16_;
  auto tmp_buf_str = "(float16_t *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(tmp_buf);
  int cur_stride = matmul_param_.col_8_ - kDefaultTaskId * stride;
  int current_oc = MSMIN(stride, cur_stride);
  int post_stride = conv_param_->output_channel_ - kDefaultTaskId * stride;
  int post_res = MSMIN(stride, post_stride);
  auto tmp_buf_post =
    static_cast<uint16_t *>(tmp_buffer_) + kDefaultTaskId * stride * kernel_plane_ * matmul_param_.row_16_;
  auto tmp_buf_post_str = "(float16_t *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(tmp_buf_post);
  auto tmp_output = static_cast<uint16_t *>(packed_output_) + kDefaultTaskId * stride * output_plane_;
  auto tmp_output_str = "(float16_t *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(tmp_output);
  auto tmp_bias = static_cast<uint16_t *>(packed_bias_) + kDefaultTaskId * stride;
  auto tmp_bias_str = "(float16_t *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(tmp_bias);

  std::string src_in_ptr_str = allocator_->GetRuntimeAddr(input_tensor_);
  std::string src_out_ptr_str = allocator_->GetRuntimeAddr(output_tensor_);

  for (int batch_index = 0; batch_index < conv_param_->input_batch_; batch_index++) {
    input_ptr_ = src_in_ptr_str + "+" + std::to_string(batch_index * input_plane_ * conv_param_->input_channel_);
    output_ptr_ = src_out_ptr_str + "+" + std::to_string(batch_index * output_plane_ * conv_param_->output_channel_);
    code.CodeFunction("RowMajor2Col16MajorFp16Opt", input_ptr_, packed_input_str, matmul_param_.row_,
                      matmul_param_.deep_);
    if (current_oc > 0) {
      code.CodeFunction("MatMulFp16", packed_input_, tmp_weight_str, tmp_buf_str, nullptr, ActType_No,
                        matmul_param_.deep_, matmul_param_.row_, current_oc, 0, OutType_C8);
    }
    if (post_res > 0) {
      code.CodeFunction("DeConvPostFp16", tmp_buf_post_str, tmp_output_str, tmp_bias_str, output_ptr_, post_res,
                        "&conv_parameter");
    }
    code.CodeFunction("PackNC8HW8ToNHWCFp16", packed_output_str, output_ptr_, 1,
                      conv_param_->output_w_ * conv_param_->output_h_, conv_param_->output_channel_);
  }
  context->AppendCode(code.str());
  return RET_OK;
}
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat16, PrimitiveType_Conv2dTransposeFusion,
                   CPUOpCoderCreator<DeConvolutionFP16Coder>);
}  // namespace mindspore::lite::micro::nnacl
