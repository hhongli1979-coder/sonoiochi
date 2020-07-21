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
#include <iostream>
#include <memory>
#include "utils/log_adapter.h"
#include "common/common_test.h"
#include "common/file_utils.h"
#include "mindspore/lite/src/backend/arm/base/convolution_base.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/ops/ops.h"

namespace mindspore {
class TestDeconvDwFp32 : public UT::Common {
 public:
  TestDeconvDwFp32(){};
};

void InitDeconvDwParam(ConvParameter *conv_param) {
  conv_param->input_batch_ = 1;
  conv_param->input_h_ = 5;
  conv_param->input_w_ = 5;
  conv_param->input_channel_ = 6;

  conv_param->output_batch_ = 1;
  conv_param->output_h_ = 9;
  conv_param->output_w_ = 9;
  conv_param->output_channel_ = 6;

  conv_param->kernel_h_ = 3;
  conv_param->kernel_w_ = 3;

  conv_param->stride_h_ = 2;
  conv_param->stride_w_ = 2;

  conv_param->dilation_h_ = 1;
  conv_param->dilation_w_ = 1;

  conv_param->pad_h_ = 1;
  conv_param->pad_w_ = 1;

  conv_param->thread_num_ = 1;
}

void InitDeconvDwCreator(std::vector<tensor::Tensor *> *inputs, std::vector<tensor::Tensor *> *outputs,
                         const ConvParameter *conv_param) {
  // prepare input, format NHWC
  size_t input_size;
  std::string input_path = "./test_data/deconvDw/deconvDw_input.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));

  auto *input = new tensor::Tensor;
  input->set_data_type(kNumberTypeFloat32);
  input->SetFormat(schema::Format_NHWC);
  input->set_shape({conv_param->input_batch_, conv_param->input_h_, conv_param->input_w_, conv_param->input_channel_});
  input->MallocData();
  memcpy(input->Data(), input_data, input_size);

  // prepare weight, format co kh kw ci, ci = 1
  size_t weight_size;
  std::string weight_path = "./test_data/deconvDw/deconvDw_weight.bin";
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));

  auto *weight = new tensor::Tensor;
  weight->set_data_type(kNumberTypeFloat32);
  weight->set_shape({conv_param->output_channel_, conv_param->kernel_h_, conv_param->kernel_w_, 1});
  weight->MallocData();
  memcpy(weight->Data(), weight_data, weight_size);

  // prepare bias
  auto *bias = new tensor::Tensor;
  bias->set_data_type(kNumberTypeFloat32);
  bias->set_shape({conv_param->output_channel_});
  bias->MallocData();
  memset(bias->Data(), 0, bias->ElementsNum() * sizeof(float));

  inputs->push_back(input);
  inputs->push_back(weight);
  inputs->push_back(bias);

  // malloc output buffer, for arm cpu, format: N C4 H W 4
  auto *output = new tensor::Tensor;
  output->set_data_type(kNumberTypeFloat32);
  output->set_shape({conv_param->output_batch_, conv_param->output_h_, conv_param->output_w_,
                     UP_DIV(conv_param->output_channel_, 4) * 4});
  output->MallocData();
  memset(output->Data(), 0, output->ElementsNum() * sizeof(float));

  output->set_shape(
    {conv_param->output_batch_, conv_param->output_h_, conv_param->output_w_, conv_param->output_channel_});
  output->SetFormat(schema::Format_NHWC);
  outputs->push_back(output);
}

TEST_F(TestDeconvDwFp32, DeconvDwFp32Accuracy) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitDeconvDwParam(conv_param);

  // init ctx
  auto ctx = new Context();
  ctx->threadNum = 1;

  // init tensor
  std::vector<tensor::Tensor *> inputs;
  std::vector<tensor::Tensor *> outputs;
  InitDeconvDwCreator(&inputs, &outputs, conv_param);

  // register op
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_DeDepthwiseConv2D};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs, outputs, (OpParameter *)conv_param, ctx, desc);
  ASSERT_NE(kernel, nullptr);
  // op run
  kernel->Run();

  std::cout << "==================output data=================" << std::endl;
  size_t packed_output_size = conv_param->output_batch_ * C4NUM * UP_DIV(conv_param->output_channel_, C4NUM) *
                              conv_param->output_h_ * conv_param->output_w_;
  auto output_ptr = (float *)outputs[0]->Data();
  for (int i = 0; i < 20; i++) {
    std::cout << output_ptr[i] << ", ";
  }
  std::cout << std::endl;

  // read output data, format NCHW
  size_t output_size;
  std::string output_path = "./test_data/deconvDw/deconvDw_output.bin";
  auto correct_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(output_path.c_str(), &output_size));

  // compare data, adjust calib data: NCHW -> N C4 H W 4
  float *packed_correct_data = reinterpret_cast<float *>(malloc(packed_output_size * sizeof(float)));
  memset(packed_correct_data, 0, packed_output_size * sizeof(float));
  PackNCHWToNC4HW4Fp32(correct_data, packed_correct_data, conv_param->output_batch_,
                       conv_param->output_h_ * conv_param->output_w_, conv_param->output_channel_);
  // compare
  CompareOutputData(output_ptr, packed_correct_data, packed_output_size, 0.00001);

  delete conv_param;
  for (int i = 0; i < inputs.size(); i++) {
    delete inputs[i];
  }
  for (int i = 0; i < outputs.size(); i++) {
    delete outputs[i];
  }
  delete kernel;
  delete correct_data;
  delete packed_correct_data;
  MS_LOG(INFO) << "TestDeconvDwFp32 accuracy passed";
}
}  // namespace mindspore
