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
#include "src/common/file_utils.h"
#include "mindspore/lite/src/runtime/kernel/arm/base/convolution_base.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/ops/ops.h"

namespace mindspore {
class TestConvolutionDwInt8 : public UT::Common {
 public:
  TestConvolutionDwInt8(){};
};

void InitConvDwParamInt8(ConvParameter *conv_param) {
  conv_param->input_batch_ = 1;
  conv_param->input_h_ = 4;
  conv_param->input_w_ = 4;
  conv_param->input_channel_ = 1;

  conv_param->output_batch_ = 1;
  conv_param->output_h_ = 3;
  conv_param->output_w_ = 3;
  conv_param->output_channel_ = 1;

  conv_param->kernel_h_ = 2;
  conv_param->kernel_w_ = 2;

  conv_param->stride_h_ = 1;
  conv_param->stride_w_ = 1;

  conv_param->dilation_h_ = 1;
  conv_param->dilation_w_ = 1;

  conv_param->pad_h_ = 0;
  conv_param->pad_w_ = 0;

  conv_param->thread_num_ = 1;
}

void InitConvDwCreatorInt8(std::vector<lite::tensor::Tensor *> *inputs, std::vector<lite::tensor::Tensor *> *outputs,
                           const ConvParameter *conv_param) {
  // prepare input, format NHWC
  std::vector<int8_t> input_data = {30, 14, 42, 54, 44, 67, 46, 28, 36, 14, 35, 6, 31, 8, 71, 22};
  auto *input = new lite::tensor::Tensor;
  input->set_data_type(kNumberTypeInt8);
  input->SetFormat(schema::Format_NHWC);
  input->set_shape({conv_param->input_batch_, conv_param->input_h_, conv_param->input_w_, conv_param->input_channel_});
  input->MallocData();
  memcpy(input->Data(), input_data.data(), input_data.size() * sizeof(int8_t));
  auto input_quant = new lite::tensor::QuantArg();
  input_quant->scale = 0.01345781;
  input_quant->zeroPoint = 1;
  input->AddQuantParam(*input_quant);

  // prepare weight, format co kh kw ci, ci = 1
  std::vector<int8_t> weight_data = {32, 48, 47, 44};
  auto *weight = new lite::tensor::Tensor;
  weight->set_data_type(kNumberTypeInt8);
  weight->set_shape({conv_param->output_channel_, conv_param->kernel_h_, conv_param->kernel_w_, 1});
  weight->MallocData();
  memcpy(weight->Data(), weight_data.data(), weight_data.size() * sizeof(int8_t));
  auto weight_quant = new lite::tensor::QuantArg();
  weight_quant->scale = 0.0276491;
  weight_quant->zeroPoint = 28;
  weight->AddQuantParam(*weight_quant);

  // prepare bias
  auto *bias = new lite::tensor::Tensor;
  bias->set_data_type(kNumberTypeInt32);
  bias->set_shape({conv_param->output_channel_});
  bias->MallocData();
  memset(bias->Data(), 0, bias->ElementsNum() * sizeof(int32_t));

  inputs->push_back(input);
  inputs->push_back(weight);
  inputs->push_back(bias);

  // malloc output buffer, for arm cpu, format: N C4 H W 4
  auto *output = new lite::tensor::Tensor;
  output->set_data_type(kNumberTypeInt8);
  output->set_shape(
    {conv_param->output_batch_, conv_param->output_h_, conv_param->output_w_, conv_param->output_channel_});
  output->SetFormat(schema::Format_NHWC);
  output->MallocData();
  memset(output->Data(), 0, output->ElementsNum() * sizeof(int8_t));
  auto output_quant = new lite::tensor::QuantArg();
  output_quant->scale = 0.138291;
  output_quant->zeroPoint = 5;
  output->AddQuantParam(*output_quant);
  outputs->push_back(output);
}

TEST_F(TestConvolutionDwInt8, ConvDwInt8Accuracy) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvDwParamInt8(conv_param);

  // init ctx
  auto ctx = new Context();
  ctx->threadNum = 1;

  // init tensor
  std::vector<lite::tensor::Tensor *> inputs;
  std::vector<lite::tensor::Tensor *> outputs;
  InitConvDwCreatorInt8(&inputs, &outputs, conv_param);

  // register op
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_DepthwiseConv2D};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs, outputs, (OpParameter *)conv_param, ctx, desc);
  ASSERT_NE(kernel, nullptr);
  // op run
  kernel->Run();

  std::cout << "==================output data=================" << std::endl;
  auto output_ptr = (int8_t *)outputs[0]->Data();
  for (int i = 0; i < outputs[0]->ElementsNum(); i++) {
    std::cout << (int)output_ptr[i] << ", ";
  }
  std::cout << std::endl;

  // read output data, format NHWC
  std::vector<int8_t> correct_data = {11, 13, 12, 11, 10, 9, 8, 10, 10};

  // compare
  CompareOutputData(output_ptr, correct_data.data(), outputs[0]->ElementsNum(), 0.00001);

  delete conv_param;
  for (int i = 0; i < inputs.size(); i++) {
    delete inputs[i];
  }
  for (int i = 0; i < outputs.size(); i++) {
    delete outputs[i];
  }
  delete kernel;
  MS_LOG(INFO) << "TestConvolutionDwInt8 accuracy passed";
}

}  // namespace mindspore
