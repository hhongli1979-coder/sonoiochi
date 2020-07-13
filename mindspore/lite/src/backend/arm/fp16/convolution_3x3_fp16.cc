/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "src/backend/arm/fp16/convolution_3x3_fp16.h"
#include "src/backend/arm/base/layout_transform.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
// using mindspore::lite::REG_OP;
using mindspore::schema::PrimitiveType_Conv2D;

namespace mindspore::kernel {
void ProcessFilterFp16(float16_t *origin_weight, float16_t *dst_weight, ConvParameter *conv_param) {
  auto input_channel = conv_param->input_channel_;
  auto output_channel = conv_param->output_channel_;
  auto kernel_plane = conv_param->kernel_w_ * conv_param->kernel_h_;
  int iC4 = UP_DIV(input_channel, C4NUM);
  int oC8 = UP_DIV(output_channel, C8NUM);

  size_t tmp_size = oC8 * C8NUM * iC4 * C4NUM * kernel_plane * sizeof(float16_t);
  auto tmp_addr = reinterpret_cast<float16_t *>(malloc(tmp_size));
  memset(tmp_addr, 0, tmp_size);

  PackWeightToC4Fp16(origin_weight, tmp_addr, conv_param);
  Conv3x3Fp16FilterTransform(tmp_addr, dst_weight, iC4, output_channel, kernel_plane);

  free(tmp_addr);
}

int Convolution3x3FP16CPUKernel::CheckLayout(tensor::Tensor *input_tensor) {
  // input format should be NHWC, if not, transpose it.
  // todo
  auto input_format = input_tensor->GetFormat();
  if (input_format != schema::Format_NHWC) {
    switch (input_format) {
      case schema::Format_NCHW:
        break;
      case schema::Format_NC4HW4:
        break;
      default:
        break;
    }
    input_tensor->SetFormat(schema::Format_NHWC);
  } else {
    // do nothing
  }
  return 0;
}

float16_t *Convolution3x3FP16CPUKernel::ChooseInput() {
  int in_batch = conv_param_->input_batch_;
  int in_h = conv_param_->input_h_;
  int in_w = conv_param_->input_w_;
  int in_channel = conv_param_->input_channel_;

  auto input_tensor = inputs_.at(kInputIndex);
  auto ret = CheckLayout(input_tensor);
  if (ret != 0) {
    MS_LOG(ERROR) << "Check layout failed.";
    return nullptr;
  }
  auto ori_input = reinterpret_cast<float16_t *>(input_tensor->Data());
  float16_t *input_addr;
  if (ic_remainder_ == 0) {
    input_addr = ori_input;
  } else {
    for (int b = 0; b < in_batch; b++) {
      int batch_offset = b * in_channel * in_h * in_w;
      int nhwc4_batch_offset = b * UP_DIV(in_channel, C4NUM) * C4NUM * in_h * in_w;
      for (int i = 0; i < in_h * in_w; i++) {
        memcpy(nhwc4_input_ + nhwc4_batch_offset, ori_input + batch_offset, in_channel * sizeof(float16_t));
      }
    }
    input_addr = nhwc4_input_;
  }
  return input_addr;
}

void Convolution3x3FP16CPUKernel::InitTmpBuffer() {
  int tile_num = 16;
  int iC4 = UP_DIV(conv_param_->input_channel_, C4NUM);
  int oC8 = UP_DIV(conv_param_->output_channel_, C8NUM);
  // todo
  int k_plane = 36;
  size_t tile_buffer_size = thread_count_ * tile_num * k_plane * iC4 * C4NUM * sizeof(float16_t);
  tile_buffer_ = reinterpret_cast<float16_t *>(malloc(tile_buffer_size));
  memset(tile_buffer_, 0, tile_buffer_size);

  size_t block_unit_buffer_size = thread_count_ * k_plane * C4NUM * sizeof(float16_t);
  block_unit_buffer_ = reinterpret_cast<float16_t *>(malloc(block_unit_buffer_size));
  memset(block_unit_buffer_, 0, block_unit_buffer_size);

  size_t tmp_dst_buffer_size = thread_count_ * tile_num * k_plane * oC8 * C8NUM * sizeof(float16_t);
  tmp_dst_buffer_ = reinterpret_cast<float16_t *>(malloc(tmp_dst_buffer_size));
  memset(tmp_dst_buffer_, 0, tmp_dst_buffer_size);

  size_t tmp_out_size = oC8 * C8NUM * conv_param_->output_batch_ * conv_param_->output_h_ * conv_param_->output_w_ *
                        tile_num * sizeof(float16_t);
  tmp_out_ = reinterpret_cast<float16_t *>(malloc(tmp_out_size));
  memset(tmp_out_, 0, tmp_out_size);
}

int Convolution3x3FP16CPUKernel::Init() {
  ConvolutionBaseCPUKernel::Init();
  int tile_num = 16;
  auto input_channel = conv_param_->input_channel_;
  int output_batch = conv_param_->output_batch_;
  int output_h = conv_param_->output_h_;
  int output_w = conv_param_->output_w_;
  int output_channel = conv_param_->output_channel_;
  int iC4 = UP_DIV(input_channel, C4NUM);
  int oC8 = UP_DIV(output_channel, C8NUM);

  int out_w_block = UP_DIV(conv_param_->output_w_, C4NUM);
  int out_h_block = UP_DIV(conv_param_->output_h_, C4NUM);
  int output_count = out_w_block * out_h_block;
  int output_tile_count = UP_DIV(output_count, tile_num);

  // init weight
  size_t transformed_size = iC4 * C8NUM * oC8 * C8NUM * 36 * sizeof(float16_t);
  transformed_filter_addr_ = reinterpret_cast<float16_t *>(malloc(transformed_size));
  memset(transformed_filter_addr_, 0, transformed_size);
  auto weight_data = reinterpret_cast<float16_t *>(inputs_.at(kWeightIndex)->Data());
  ProcessFilterFp16(weight_data, transformed_filter_addr_, conv_param_);

  // init bias
  size_t new_bias_size = oC8 * C8NUM * sizeof(float16_t);
  bias_data_ = reinterpret_cast<float16_t *>(malloc(new_bias_size));
  memset(bias_data_, 0, new_bias_size);
  if (inputs_.size() == kInputSize2) {
    auto ori_bias_addr = reinterpret_cast<float16_t *>(inputs_.at(kBiasIndex)->Data());
    memcpy(bias_data_, ori_bias_addr, output_channel * sizeof(float16_t));
  } else {
    MS_ASSERT(inputs_.size() == kInputSize1);
  }

  // init nhwc4 input
  ic_remainder_ = input_channel % C4NUM;
  if (ic_remainder_ != 0) {
    size_t nhwc4_input_size =
      iC4 * C4NUM * conv_param_->input_batch_ * conv_param_->input_h_ * conv_param_->input_w_ * sizeof(float16_t);
    nhwc4_input_ = reinterpret_cast<float16_t *>(malloc(nhwc4_input_size));
    memset(nhwc4_input_, 0, nhwc4_input_size);
  } else {
    // do nothing
  }
  InitTmpBuffer();
  return 0;
}

int Convolution3x3FP16CPUKernel::ReSize() { return 0; }

int Convolution3x3FP16CPUKernel::Run() {
  auto input_addr = ChooseInput();
  MS_ASSERT(input_addr != nullptr);
  auto output_addr = reinterpret_cast<float16_t *>(outputs_.at(kOutputIndex)->Data());

  Conv3x3Fp16(input_addr, transformed_filter_addr_, reinterpret_cast<float16_t *>(bias_data_), output_addr,
              tile_buffer_, block_unit_buffer_, tmp_dst_buffer_, tmp_out_, conv_param_);
  return 0;
}
}  // namespace mindspore::kernel