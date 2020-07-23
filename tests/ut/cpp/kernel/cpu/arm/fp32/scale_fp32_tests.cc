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
#include "mindspore/lite/common/utils.h"
#include "common/file_utils.h"
#include "mindspore/lite/src/backend/arm/fp32/scale.h"
#include "mindspore/lite/src/backend/arm/opclib/scale.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"

namespace mindspore {
namespace {
void CompareOutput(float *output_data, float *correct_data, int size) {
  std::cout << "Compare scale outout:\n";
  for (int i = 0; i < size && i < 30; i++) {
    std::cout << output_data[i] << " ";
  }
  std::cout << std::endl;

  float error = 0;
  for (size_t i = 0; i < size; i++) {
    float abs = fabs(output_data[i] - correct_data[i]);
    ASSERT_LE(abs, 0.00001);
  }
}
}  // namespace
class TestScaleFp32 : public UT::Common {
 public:
  TestScaleFp32(){};
};

void InitScaleParamFP32(ScaleParameter *scale_param) {
  // input shape 2x2x3x2
  int out_count = 2;
  int channel = 6;
  int in_stride = 2;
  int axis = 1;
  int num_axis = 2;
  scale_param->out_count_ = out_count;
  scale_param->channel_ = channel;
  scale_param->in_stride_ = in_stride;
  scale_param->axis_ = axis;
  scale_param->num_axis_ = num_axis;
}

void InitScaleParamFP32_test2(ScaleParameter *scale_param) {
  // input shape 1x2x3x4
  int out_count = 1;
  int channel = 6;
  int in_stride = 4;
  int axis = 1;
  int num_axis = 2;
  scale_param->out_count_ = out_count;
  scale_param->channel_ = channel;
  scale_param->in_stride_ = in_stride;
  scale_param->axis_ = axis;
  scale_param->num_axis_ = num_axis;
}

TEST_F(TestScaleFp32, ScaleFp32) {
  // prepare stage
  auto scale_param = new ScaleParameter();
  InitScaleParamFP32(scale_param);

  int input_shape[4] = {2, 2, 3, 2};
  float input_data[24] = {
    1.62434536,  -0.61175641, -0.52817175, -1.07296862, 0.86540763,  -2.3015387,  1.74481176, -0.7612069,
    0.3190391,   -0.24937038, 1.46210794,  -2.06014071, -0.3224172,  -0.38405435, 1.13376944, -1.09989127,
    -0.17242821, -0.87785842, 0.04221375,  0.58281521,  -1.10061918, 1.14472371,  0.90159072, 0.50249434,
  };

  float *args[2];
  float scale[6] = {1.62434536, -0.61175641, -0.52817175, -1.07296862, 0.86540763, -2.3015387};
  float offset[6] = {17.44811764, -7.61206901, 3.19039096, -2.49370375, 14.62107937, -20.60140709};
  args[0] = scale;
  args[1] = offset;

  float output_data[24];
  float correct[24] = {
    20.0866155,  16.45441395, -7.28895655,  -6.95567357,  2.7333071,   4.40599869,  -4.36583203,  -1.67695264,
    14.89717824, 14.40527234, -23.96650509, -15.85991353, 16.92440075, 16.82428073, -8.30565974,  -6.93920347,
    3.28146267,  3.65405098,  -2.53899778,  -3.11904619,  13.66859514, 15.611732,   -22.67645303, -21.75791726,
  };

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  // warm up loop
  for (int i = 0; i < 3; i++) {
    DoScale(input_data, output_data, scale, offset, 0, scale_param->out_count_ * scale_param->channel_, scale_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    DoScale(input_data, output_data, scale, offset, 0, scale_param->out_count_ * scale_param->channel_, scale_param);
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  printf("==================output data=================\n");
  for (int i = 0; i < 3; i++) {
    std::cout << output_data[i] << " ,";
  }
  std::cout << std::endl;

  CompareOutput(output_data, correct, 24);

  delete scale_param;
  MS_LOG(INFO) << "TestScaleFp32 passed";
}

TEST_F(TestScaleFp32, ScaleFp32_test2) {
  // prepare stage
  auto scale_param = new ScaleParameter();
  InitScaleParamFP32_test2(scale_param);

  int input_shape[4] = {1, 2, 3, 4};
  float input_data[24] = {
    1.62434536,  -0.61175641, -0.52817175, -1.07296862, 0.86540763,  -2.3015387,  1.74481176, -0.7612069,
    0.3190391,   -0.24937038, 1.46210794,  -2.06014071, -0.3224172,  -0.38405435, 1.13376944, -1.09989127,
    -0.17242821, -0.87785842, 0.04221375,  0.58281521,  -1.10061918, 1.14472371,  0.90159072, 0.50249434,
  };

  float *args[2];
  float scale[6] = {1.62434536, -0.61175641, -0.52817175, -1.07296862, 0.86540763, -2.3015387};
  float offset[6] = {17.44811764, -7.61206901, 3.19039096, -2.49370375, 14.62107937, -20.60140709};
  args[0] = scale;
  args[1] = offset;

  float output_data[24];
  float correct[24] = {20.0866155,  16.45441395, 16.59018431,  15.70524604,  -8.14148768,  -6.20408795,
                       -8.6794688,  -7.14639581, 3.02188352,   3.32210135,   2.41814685,   4.27849909,
                       -2.14776021, -2.08162548, -3.71020279,  -1.31355494,  14.47185868,  13.861374,
                       14.65761147, 15.1254521,  -18.06828947, -23.23603301, -22.67645303, -21.75791726};

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  // warm up loop
  for (int i = 0; i < 3; i++) {
    DoScale(input_data, output_data, scale, offset, 0, scale_param->out_count_ * scale_param->channel_, scale_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    DoScale(input_data, output_data, scale, offset, 0, scale_param->out_count_ * scale_param->channel_, scale_param);
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  printf("==================output data=================\n");
  for (int i = 0; i < 3; i++) {
    std::cout << output_data[i] << " ,";
  }
  std::cout << std::endl;

  CompareOutput(output_data, correct, 24);

  delete scale_param;
  MS_LOG(INFO) << "TestScaleFp32_test2 passed";
}

TEST_F(TestScaleFp32, Scale2_test_0) {
  // prepare stage
  auto scale_param = new ScaleParameter();
  InitScaleParamFP32(scale_param);

  std::vector<int> shape0 = {2, 2, 3, 2};
  std::vector<float> input_data = {
    1.62434536,  -0.61175641, -0.52817175, -1.07296862, 0.86540763,  -2.3015387,  1.74481176, -0.7612069,
    0.3190391,   -0.24937038, 1.46210794,  -2.06014071, -0.3224172,  -0.38405435, 1.13376944, -1.09989127,
    -0.17242821, -0.87785842, 0.04221375,  0.58281521,  -1.10061918, 1.14472371,  0.90159072, 0.50249434,
  };

  std::vector<float> scale = {1.62434536, -0.61175641, -0.52817175, -1.07296862, 0.86540763, -2.3015387};
  std::vector<float> offset = {17.44811764, -7.61206901, 3.19039096, -2.49370375, 14.62107937, -20.60140709};
  std::vector<int> shape1 = {6};
  std::vector<int> shape2 = {6};

  float output_data[24] = {0};
  float correct[24] = {
    20.0866155,  16.45441395, -7.28895655,  -6.95567357,  2.7333071,   4.40599869,  -4.36583203,  -1.67695264,
    14.89717824, 14.40527234, -23.96650509, -15.85991353, 16.92440075, 16.82428073, -8.30565974,  -6.93920347,
    3.28146267,  3.65405098,  -2.53899778,  -3.11904619,  13.66859514, 15.611732,   -22.67645303, -21.75791726,
  };
  std::vector<int> output_shape = {2, 2, 3, 2};
  tensor::Tensor input_tensor0;
  input_tensor0.SetData(input_data.data());
  input_tensor0.set_shape(shape0);

  tensor::Tensor scale_tensor;
  scale_tensor.SetData(scale.data());
  scale_tensor.set_shape(shape1);

  tensor::Tensor offset_tensor;
  offset_tensor.SetData(offset.data());
  offset_tensor.set_shape(shape2);

  std::vector<tensor::Tensor *> inputs_tensor(3);
  inputs_tensor[0] = &input_tensor0;
  inputs_tensor[1] = &scale_tensor;
  inputs_tensor[2] = &offset_tensor;
  std::vector<tensor::Tensor *> outputs_tensor;
  tensor::Tensor output0_tensor;
  outputs_tensor.push_back(&output0_tensor);
  output0_tensor.SetData(output_data);
  output0_tensor.set_data_type(input_tensor0.data_type());
  output0_tensor.set_shape(input_tensor0.shape());

  lite::Context *ctx = new lite::Context();
  ctx->threadNum = 2;
  scale_param->op_parameter_.type_ = schema::PrimitiveType_Scale;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Scale};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)scale_param, ctx, desc);
  ASSERT_NE(kernel, nullptr);
  auto output_tensor_shape = output0_tensor.shape();
  ASSERT_EQ(output_tensor_shape, output_shape);
  kernel->Run();

  CompareOutput(output_data, correct, 24);
  input_tensor0.SetData(nullptr);
  scale_tensor.SetData(nullptr);
  offset_tensor.SetData(nullptr);
  output0_tensor.SetData(nullptr);
  std::cout << "test Scale2_test_0 success.\n";
}

}  // namespace mindspore
