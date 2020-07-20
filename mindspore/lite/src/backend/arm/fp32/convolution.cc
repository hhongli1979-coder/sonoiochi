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

#include "src/backend/arm/fp32/convolution.h"
#include "schema/model_generated.h"
#include "src/kernel_factory.h"
#include "include/errorcode.h"
#include "src/runtime/runtime_api.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Conv2D;

namespace mindspore::kernel {
int ConvolutionCPUKernel::Init() {
  auto ret = ConvolutionBaseCPUKernel::Init();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "ConvolutionBase init failed.";
    return RET_ERROR;
  }
  int tile_num = 8;
  int kernel_h = conv_param_->kernel_h_;
  int kernel_w = conv_param_->kernel_w_;
  int in_batch = conv_param_->input_batch_;
  int in_channel = conv_param_->input_channel_;
  int ic4 = UP_DIV(in_channel, C4NUM);
  int out_channel = conv_param_->output_channel_;
  int oc8 = UP_DIV(out_channel, C8NUM);
  int kernel_block = UP_DIV(out_channel, tile_num);
  int channel_block = UP_DIV(in_channel, C4NUM);
  int kernel_plane = kernel_h * kernel_w;
  int pack_weight_size = kernel_block * channel_block * tile_num * C4NUM * kernel_plane;

  // init weight
  auto origin_weight = reinterpret_cast<float *>(inputs_.at(kWeightIndex)->Data());
  packed_weight_ = reinterpret_cast<float *>(malloc(pack_weight_size * sizeof(float)));
  memset(packed_weight_, 0, pack_weight_size * sizeof(float));
  PackWeightFp32(origin_weight, conv_param_, packed_weight_);

  // init bias
  bias_data_ = reinterpret_cast<float *>(malloc(oc8 * C8NUM * sizeof(float)));
  memset(bias_data_, 0, oc8 * C8NUM * sizeof(float));
  if (inputs_.size() == kInputSize2) {
    auto ori_bias = reinterpret_cast<float *>(inputs_.at(kBiasIndex)->Data());
    memcpy(bias_data_, ori_bias, out_channel * sizeof(float));
  } else {
    MS_ASSERT(inputs_.size() == kInputSize1);
  }

  // malloc packed_inputs
  int output_count = conv_param_->output_h_ * conv_param_->output_w_;
  int output_tile_count = UP_DIV(output_count, tile_num);
  int unit_size = kernel_plane * channel_block * C4NUM;
  int packed_input_size = output_tile_count * tile_num * unit_size;
  packed_input_ = reinterpret_cast<float *>(malloc(in_batch * packed_input_size * sizeof(float)));
  memset(packed_input_, 0, in_batch * packed_input_size * sizeof(float));
  size_t nhwc4_input_size =
    ic4 * C4NUM * conv_param_->input_batch_ * conv_param_->input_h_ * conv_param_->input_w_ * sizeof(float);
  nhwc4_input_ = malloc(nhwc4_input_size);
  memset(nhwc4_input_, 0, nhwc4_input_size);

  // tmp out
  tmp_output_block_ = reinterpret_cast<float *>(ctx_->allocator->Malloc(tile_num * out_channel * sizeof(float)));
  auto output_tensor = outputs_.at(kOutputIndex);
  output_tensor->SetFormat(schema::Format_NC4HW4);

  auto input_tensor = inputs_.at(kInputIndex);
  ret = CheckLayout(input_tensor);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Check layout failed.";
    return RET_ERROR;
  }
  return RET_OK;
}

int ConvolutionCPUKernel::ReSize() { return RET_OK; }

int ConvolutionCPUKernel::RunImpl(int task_id) {
  auto output_addr = reinterpret_cast<float *>(outputs_.at(kOutputIndex)->Data());
  ConvFp32(reinterpret_cast<float *>(nhwc4_input_), packed_input_, packed_weight_,
           reinterpret_cast<float *>(bias_data_), tmp_output_block_, output_addr, task_id, conv_param_);
  return RET_OK;
}

int ConvolutionImpl(int task_id, LiteParallelGroupEnv *penv, void *cdata) {
  auto conv = (ConvolutionCPUKernel *)cdata;
  auto error_code = conv->RunImpl(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "Convolution Run error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int ConvolutionCPUKernel::Run() {
  auto input_tensor = inputs_.at(kInputIndex);
  auto ori_input_data = input_tensor->Data();
  int in_batch = conv_param_->input_batch_;
  int in_h = conv_param_->input_h_;
  int in_w = conv_param_->input_w_;
  int in_channel = conv_param_->input_channel_;
  convert_func_(ori_input_data, nhwc4_input_, in_batch, in_h * in_w, in_channel);
  // todo
  int error_code = LiteBackendParallelLaunch(ConvolutionImpl, this, thread_count_);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "conv error error_code[" << error_code << "]";
    return RET_ERROR;
  }
  //  auto output_addr = reinterpret_cast<float *>(outputs_.at(kOutputIndex)->Data());

  //  ConvFp32(reinterpret_cast<float *>(nhwc4_input_), packed_input_, packed_weight_,
  //           reinterpret_cast<float *>(bias_data_), tmp_output_block_, output_addr, conv_param_);
  return RET_OK;
}

}  // namespace mindspore::kernel
