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
#include "include/errorcode.h"
#include "src/runtime/runtime_api.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Conv2D;

namespace mindspore::kernel {
void WinogradFilterTransform(const float *weight_data, Matrix *trans_weight, int kernel_unit, int input_unit,
                             ConvParameter *conv_param) {
  // original weight format : ohwi
  auto channel_in = conv_param->input_channel_;
  auto channel_out = conv_param->output_channel_;
  int input_unit_square = input_unit * input_unit;

  // generate matrix_G && matrix_GT
  auto matrix_g = TransformMatrixGenerator(input_unit, kernel_unit);
  auto matrix_gt = TransformMatrixGenerator(kernel_unit, input_unit);
  ChooseMatrixG(matrix_g, matrix_gt);
  auto matrix_g_data = reinterpret_cast<float *>(matrix_g->GetData());
  auto matrix_gt_data = reinterpret_cast<float *>(matrix_gt->GetData());
  //  auto matrix_g_data = reinterpret_cast<float *>(matrix_g->data_);
  //  auto matrix_gt_data = reinterpret_cast<float *>(matrix_gt->data_);

  // trans_filter = G*g*GT (g represents weight_data)
  // separate into two steps ===> tmp = G*g ===> out = tmp * GT
  auto tmp_weight_data = reinterpret_cast<float *>(malloc(kernel_unit * kernel_unit * sizeof(float)));
  auto tmp_data = reinterpret_cast<float *>(malloc(input_unit * kernel_unit * sizeof(float)));
  auto trans_out_data = reinterpret_cast<float *>(malloc(input_unit * input_unit * sizeof(float)));
  bool row = true;
  auto trans_weight_data = reinterpret_cast<float *>(trans_weight->GetData());
  std::vector<int> strides = trans_weight->GetStride();

  int kernel_plane_stride = channel_in;
  for (int i = 0; i < channel_out; i++) {
    int oc8_block = i / C8NUM;
    int oc8_res = i % C8NUM;
    int input_oz_offset = i * kernel_unit * kernel_unit * channel_in;
    int output_oz_offset = oc8_block * strides[1] + oc8_res;
    for (int j = 0; j < channel_in; j++) {
      int ic4_block = j / C4NUM;
      int ic4_res = j % C4NUM;
      int input_iz_offset = input_oz_offset + j;
      int output_iz_offset = output_oz_offset + ic4_block * strides[2] + ic4_res * strides[3];
      for (int k = 0; k < kernel_unit * kernel_unit; k++) {
        int input_xy_offset = input_iz_offset + k * kernel_plane_stride;
        tmp_weight_data[k] = *(weight_data + input_xy_offset);
      }
      // now we only support row-major matrix-multiply
      // tmp = G * g
      MatrixMultiply(matrix_g_data, tmp_weight_data, tmp_data, input_unit, kernel_unit, kernel_unit, row);
      // out = tmp * GT
      MatrixMultiply(tmp_data, matrix_gt_data, trans_out_data, input_unit, kernel_unit, input_unit, row);

      for (int z = 0; z < input_unit_square; z++) {
        int output_xy_offset = output_iz_offset + z * strides[1];
        *(trans_weight_data + output_xy_offset) = trans_out_data[z];
      }
    }
  }
  free(tmp_weight_data);
  free(tmp_data);
  free(trans_out_data);
  delete matrix_g;
  delete matrix_gt;
}

void ConvolutionWinogradCPUKernel::InitTmpBuffer() {
  int channel_in = conv_param_->input_channel_;
  int channel_out = conv_param_->output_channel_;
  int output_h = conv_param_->output_h_;
  int output_w = conv_param_->output_w_;
  int ic4 = UP_DIV(channel_in, BLOCK);
  int oc4 = UP_DIV(channel_out, BLOCK);
  int oc8 = UP_DIV(channel_out, C8NUM);
  tmp_data_ = reinterpret_cast<float *>(malloc(C4NUM * input_unit_ * input_unit_ * sizeof(float)));
  memset(tmp_data_, 0, C4NUM * input_unit_ * input_unit_ * sizeof(float));

  // todo
  auto trans_matrix_data_size = input_unit_ * input_unit_ * ic4 * oc8 * C4NUM * C8NUM * sizeof(float);
  auto aa = malloc(trans_matrix_data_size);
  memset(aa, 0, trans_matrix_data_size);
  trans_weight_ = new Matrix();
  trans_weight_->SetData(aa);
  //  trans_weight_->data_ = reinterpret_cast<float *>(malloc(trans_matrix_data_size));

  trans_weight_->SetNDim(5);
  std::vector<int> shapes;
  std::vector<int> strides;
  shapes.push_back(input_unit_ * input_unit_);
  shapes.push_back(oc8);
  shapes.push_back(ic4);
  shapes.push_back(C8NUM);
  shapes.push_back(C4NUM);

  for (int i = 0; i < 4; i++) {
    int stride = 1;
    for (int j = i + 1; j < 5; j++) {
      stride *= shapes[j];
    }
    strides.push_back(stride);
  }
  trans_weight_->SetShape(shapes);
  trans_weight_->SetStride(strides);

  size_t tile_buffer_size = thread_count_ * TILE_NUM * input_unit_ * input_unit_ * ic4 * C4NUM * sizeof(float);
  trans_input_ = reinterpret_cast<float *>(malloc(tile_buffer_size));
  memset(trans_input_, 0, tile_buffer_size);
  gemm_out_ = reinterpret_cast<float *>(malloc(output_h * output_w * oc4 * C4NUM * sizeof(float)));
  int out_w_block = UP_DIV(output_w, output_unit_);
  int out_h_block = UP_DIV(output_h, output_unit_);
  tmp_out_data_ = reinterpret_cast<float *>(
    malloc(out_w_block * out_h_block * output_unit_ * output_unit_ * oc4 * C4NUM * sizeof(float)));
  tmp_buffer_address_list_[0] = trans_input_;
  tmp_buffer_address_list_[1] = gemm_out_;
  tmp_buffer_address_list_[2] = tmp_out_data_;
  tmp_buffer_address_list_[3] = tmp_data_;
}

int ConvolutionWinogradCPUKernel::Init() {
  ConvolutionBaseCPUKernel::Init();
  kernel_unit_ = conv_param_->kernel_h_;
  input_unit_ = output_unit_ + kernel_unit_ - 1;
  conv_param_->input_unit_ = input_unit_;
  conv_param_->output_unit_ = output_unit_;
  int output_channel = conv_param_->output_channel_;
  int oc4 = UP_DIV(output_channel, C4NUM);
  int ic4 = UP_DIV(conv_param_->input_channel_, C4NUM);
  // malloc tmp buffer
  InitTmpBuffer();

  // init weight
  // todo
  auto weight_tensor = inputs_.at(kWeightIndex);
  auto weight_data = reinterpret_cast<float *>(weight_tensor->Data());
  std::cout << "ori weight data before: " << std::endl;
  for (int i = 0; i < 100; i++) {
    std::cout << weight_data[i] << ", ";
  }
  std::cout << std::endl;
  auto tmp_weight_data = reinterpret_cast<float *>(trans_weight_->GetData());
  std::cout << "trans weight data before: " << std::endl;
  for (int i = 0; i < 100; i++) {
    std::cout << tmp_weight_data[i] << ", ";
  }
  std::cout << std::endl;
  WinogradFilterTransform(weight_data, trans_weight_, kernel_unit_, input_unit_, conv_param_);
  std::cout << "trans weight data: " << std::endl;
  for (int i = 0; i < 100; i++) {
    std::cout << tmp_weight_data[i] << ", ";
  }
  std::cout << std::endl;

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
  // choose input transformer function (4x4 unit or 8x8 unit)
  input_trans_func_ = GetInputTransFunc(input_unit_);
  output_trans_func_ = GetOutputTransFunc(input_unit_, output_unit_);
  size_t nhwc4_input_size =
    ic4 * C4NUM * conv_param_->input_batch_ * conv_param_->input_h_ * conv_param_->input_w_ * sizeof(float);
  nhwc4_input_ = malloc(nhwc4_input_size);
  memset(nhwc4_input_, 0, nhwc4_input_size);

  auto input_tensor = inputs_.at(kInputIndex);
  auto ret = CheckLayout(input_tensor);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Check layout failed.";
    return RET_ERROR;
  }
  auto output_tensor = outputs_.at(kOutputIndex);
  output_tensor->SetFormat(schema::Format_NHWC);
  return RET_OK;
}

int ConvolutionWinogradCPUKernel::ReSize() { return RET_OK; }

int ConvolutionWinogradCPUKernel::RunImpl(int task_id) {
  auto output_addr = reinterpret_cast<float *>(outputs_.at(kOutputIndex)->Data());
  ConvWinogardFp32(reinterpret_cast<float *>(nhwc4_input_), reinterpret_cast<float *>(trans_weight_->GetData()),
                   reinterpret_cast<const float *>(bias_data_), output_addr, tmp_buffer_address_list_, task_id,
                   conv_param_, input_trans_func_, output_trans_func_);
  return RET_OK;
}

int ConvolutionWinogradImpl(int task_id, LiteParallelGroupEnv *penv, void *cdata) {
  auto conv = (ConvolutionWinogradCPUKernel *)cdata;
  auto error_code = conv->RunImpl(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "ConvolutionWinograd Run error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int ConvolutionWinogradCPUKernel::Run() {
  auto input_tensor = inputs_.at(kInputIndex);
  auto ori_input_data = input_tensor->Data();
  int in_batch = conv_param_->input_batch_;
  int in_h = conv_param_->input_h_;
  int in_w = conv_param_->input_w_;
  int in_channel = conv_param_->input_channel_;
  convert_func_(ori_input_data, nhwc4_input_, in_batch, in_h * in_w, in_channel);

  int error_code = LiteBackendParallelLaunch(ConvolutionWinogradImpl, this, thread_count_);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "conv winograd error error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace mindspore::kernel