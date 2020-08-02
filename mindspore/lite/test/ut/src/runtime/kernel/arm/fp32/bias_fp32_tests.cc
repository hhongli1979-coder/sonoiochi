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
#include "mindspore/lite/src/backend/arm/fp32/bias.h"
#include "mindspore/lite/src/kernel_registry.h"


namespace mindspore {

class TestBiasFp32 : public UT::Common {
 public:
  TestBiasFp32(){};
};

TEST_F(TestBiasFp32, test1) {
  auto bias_param = new ArithmeticParameter();
  int dims[] = {1, 2, 3, 4};
  bias_param->ndim_ = 4;
  for (int i = 0; i < 4; i++) {
    bias_param->in_shape0_[i] = dims[i];
    bias_param->in_shape1_[i] = 1;
    bias_param->out_shape_[i] = dims[i];
  }
  bias_param->in_shape1_[3] = dims[3];

  /* 1x2x3x4 NHWC */
  std::vector<float> in = {12.216284, 3.3466918,  15.327419, 5.234958,  0.804376,   9.952188,  14.727955,  -8.080715,
                           13.71383,  8.055829,   6.5845337, -9.25232,  -4.24519,   11.550042, 9.262012,   1.2780352,
                           6.7263746, -3.9301445, 3.764492,  -8.602078, -3.3558068, 13.619035, -2.6694393, 3.2008505};
  auto in_ptr = in.data();
  std::vector<float> bias = {0.1298929, 0.2560763, 0.6487473, 0.34415987};
  auto bias_ptr = bias.data();

  size_t size = 1 * 2 * 3 * 4;
  auto out = new float[size];

  auto tile_in = new float[size];
  auto tile_bias = new float[size];
  BroadcastAdd(in_ptr, bias_ptr, tile_in, tile_bias, out, size, bias_param);

  float correct[] = {12.346177, 3.6027682,  15.976167, 5.5791183, 0.9342689,  10.208263, 15.376702,  -7.736555,
                     13.843723, 8.311905,   7.233281,  -8.90816,  -4.1152973, 11.806118, 9.910759,   1.622195,
                     6.8562675, -3.6740682, 4.4132395, -8.257918, -3.225914,  13.875111, -2.0206919, 3.5450103};
  EXPECT_EQ(0, lite::CompareOutputData(out, correct, size));

  delete[] out;
  delete bias_param;
}

TEST_F(TestBiasFp32, BiasGradFp32) {
  // prepare stage
  auto bias_param = new ArithmeticParameter();


  size_t input_size;
  std::string input_path = "./test_data/operators/biasgradfp32_1_dy_10_28_28_7.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  std::vector<int> dim_dy({10,28,28,7});
  tensor::Tensor dy_tensor( TypeId::kNumberTypeFloat32, dim_dy);
  dy_tensor.SetData(input_data);

  std::vector<tensor::Tensor *> inputs = {&dy_tensor};

  auto output_data = new float[7];
  std::vector<int> dim_dw({7});
  tensor::Tensor dw_tensor( TypeId::kNumberTypeFloat32, dim_dw);
  dw_tensor.SetData(output_data);
  std::vector<tensor::Tensor *> outputs = {&dw_tensor};

  kernel::KernelKey desc = { kernel::kCPU , schema::PrimitiveType_BiasGrad };

  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  auto kernel_obj = creator(inputs, outputs, (OpParameter*)bias_param, NULL, desc);

  kernel_obj->Run();

  printf("==================output data=================\n");
  for (int i = 0; i < 7; i++) {
    std::cout << output_data[i] << " ,";
  }
  std::cout << std::endl;
  std::string output_path = "./test_data/operators/biasgradfp32_1_db_7.bin";
  lite::CompareOutput(output_data, output_path);

  //delete input_data;
  //delete[] output_data;
  delete bias_param;
  MS_LOG(INFO) << "BiasGradFp32 passed";
}

}  // namespace mindspore
