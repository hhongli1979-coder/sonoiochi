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

#include "src/backend/arm/fp32/convolution_winograd.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Conv2D;

namespace mindspore::kernel {
void ProcessFilterWinoGradFp32(float *origin_weight, float *dst_weight, ConvParameter *conv_param) {}

void ConvolutionWinogradCPUKernel::InitTmpBuffer() {
  int channel_in = conv_param_->input_channel_;
  int channel_out = conv_param_->output_channel_;
  int input_h = conv_param_->input_h_;
  int input_w = conv_param_->input_w_;
  int output_h = conv_param_->output_h_;
  int output_w = conv_param_->output_w_;
  int in_channel_block_num = UP_DIV(channel_in, BLOCK);
  int out_channel_block_num = UP_DIV(channel_out, BLOCK);
  tmp_data_ = (float *)(malloc(BLOCK * input_unit_ * input_unit_ * sizeof(float)));
  memset(tmp_data_, 0, BLOCK * input_unit_ * input_unit_ * sizeof(float));

  auto trans_matrix_data_size =
    input_unit_ * input_unit_ * in_channel_block_num * out_channel_block_num * BLOCK * BLOCK * sizeof(float);
  trans_weight_ = reinterpret_cast<float *>(malloc(trans_matrix_data_size));
  memset(trans_weight_, 0, trans_matrix_data_size);

  insufficient_tmp_data_ = (float *)(malloc(BLOCK * input_unit_ * input_unit_ * sizeof(float)));
  memset(insufficient_tmp_data_, 0, BLOCK * input_unit_ * input_unit_ * sizeof(float));

  gemm_out_ = (float *)(malloc(output_h * output_w * out_channel_block_num * BLOCK * sizeof(float)));

  tmp_input_data_ = (float *)(malloc(input_h * input_w * in_channel_block_num * BLOCK * sizeof(float)));
  memset(tmp_input_data_, 0, input_h * input_w * in_channel_block_num * BLOCK * sizeof(float));

  tmp_out_data_ = (float *)(malloc(output_h * output_w * out_channel_block_num * BLOCK * sizeof(float)));
}

int ConvolutionWinogradCPUKernel::Init() {
  ConvolutionBaseCPUKernel::Init();
  kernel_unit_ = conv_param_->kernel_h_;
  input_unit_ = output_unit_ + kernel_unit_ - 1;
  int output_channel = conv_param_->output_channel_;
  int oc4 = UP_DIV(output_channel, C4NUM);
  // init weight
  auto weight_tensor = inputs_.at(kWeightIndex);
  auto weight_data = reinterpret_cast<float *>(weight_tensor);
  WinogradFilterTransform(weight_data, trans_weight_, kernel_unit_, input_unit_, conv_param_);

  // init bias
  size_t new_bias_size = oc4 * C4NUM * sizeof(float);
  bias_data_ = reinterpret_cast<float *>(malloc(new_bias_size));
  memset(bias_data_, 0, new_bias_size);
  if (inputs_.size() == kInputSize2) {
    auto ori_bias_addr = reinterpret_cast<float *>(inputs_.at(kBiasIndex)->Data());
    memcpy(bias_data_, ori_bias_addr, output_channel * sizeof(float));
  } else {
    MS_ASSERT(inputs_.size() == kInputSize1);
  }

  // malloc tmp buffer
  InitTmpBuffer();
  return 0;
}

int ConvolutionWinogradCPUKernel::ReSize() { return 0; }

int ConvolutionWinogradCPUKernel::Run() {
  auto input_tensor = inputs_.at(kInputIndex);
  auto ori_input_data = input_tensor->Data();
  int in_batch = conv_param_->input_batch_;
  int in_h = conv_param_->input_h_;
  int in_w = conv_param_->input_w_;
  int in_channel = conv_param_->input_channel_;
  convert_func_(ori_input_data, nhwc4_input_, in_batch, in_h * in_w, in_channel);
  // todo
  auto *input_trans_func_param = new InputTransFucParam;
  WinogradInputTransPrepare(trans_input_, input_trans_func_param, conv_param_, output_unit_);
  auto output_addr = reinterpret_cast<float *>(outputs_.at(kOutputIndex)->Data());

  ConvWinogardFp32(reinterpret_cast<float *>(nhwc4_input_), trans_input_, tmp_input_data_, trans_weight_,
                   reinterpret_cast<const float *>(bias_data_), gemm_out_, output_addr, tmp_out_data_, tmp_data_,
                   insufficient_tmp_data_, conv_param_, output_unit_);
  delete input_trans_func_param;
  return 0;
}
}  // namespace mindspore::kernel