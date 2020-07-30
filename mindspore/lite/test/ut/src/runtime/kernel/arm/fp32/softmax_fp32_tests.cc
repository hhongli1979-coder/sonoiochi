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
#include "mindspore/core/utils/log_adapter.h"
#include "common/common_test.h"
#include "src/common/utils.h"
#include "src/common/file_utils.h"
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/softmax.h"

namespace mindspore {
class TestSoftmaxFp32 : public mindspore::Common {
 public:
  TestSoftmaxFp32(){};
};

void InitSoftmaxParamFP32(SoftmaxParameter *softmax_param) {
  softmax_param->axis_ = 1;
  softmax_param->n_dim_ = 4;
  softmax_param->element_size_ = 2352;
  softmax_param->input_shape_[0] = 1;
  softmax_param->input_shape_[1] = 28;
  softmax_param->input_shape_[2] = 28;
  softmax_param->input_shape_[3] = 3;

}

TEST_F(TestSoftmaxFp32, SoftmaxFp32) {
  // prepare stage
  auto softmax_param = new SoftmaxParameter();
  InitSoftmaxParamFP32(softmax_param);

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  size_t output_data_size = softmax_param->element_size_;

  size_t input_size;
  std::string input_path = "./test_data/conv/convfp32_input_1_28_28_3.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));

  auto sum_data = new float[softmax_param->input_shape_[softmax_param->axis_]];
  auto output_data = new float[output_data_size];
  // warm up loop
  for (int i = 0; i < 3; i++) {
    Softmax(input_data, output_data, sum_data, softmax_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    Softmax(input_data, output_data, sum_data, softmax_param);
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  printf("==================output data=================\n");
  for (int i = 0; i < 20; i++) {
    std::cout << output_data[i] << " ,";
  }
  std::cout << std::endl;

  std::string output_path = "./test_data/softmax/softmaxfp32_out_1_28_28_3.bin";
  lite::CompareOutput(output_data, output_path);

  delete input_data;
  delete[] output_data;
  delete softmax_param;
  MS_LOG(INFO) << "TestSoftmaxFp32 passed";
}
}  // namespace mindspore
