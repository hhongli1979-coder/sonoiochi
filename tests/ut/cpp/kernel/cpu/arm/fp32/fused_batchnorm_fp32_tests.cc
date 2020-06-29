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
#include <cmath>
#include <string>
#include "utils/log_adapter.h"
#include "common/common_test.h"
#include "tools/lite/common/file_utils.h"
#include "kernel/cpu/arm/opclib/opclib.h"

namespace mindspore {
class TestFusedBatchnormFp32 : public UT::Common {
 public:
  TestFusedBatchnormFp32(){};
};

void InitFusedBatchnormParam(mindspore::kernel::FusedBatchNormParameter *fused_batchnorm_param) {
  fused_batchnorm_param->epsilon_ = 0.001f;
}

TEST_F(TestFusedBatchnormFp32, FusedBatchnormFp32) {
  // prepare stage
  auto fused_batchnorm_param = new mindspore::kernel::FusedBatchNormParameter();
  InitFusedBatchnormParam(fused_batchnorm_param);

  float **ptr = (float **)malloc(sizeof(float *) * 5);
  for (size_t i = 0; i < 5; i++) {
    size_t size;
    std::string path = "./test_data/batchnorm/fusedBatchnorm_input_" + std::to_string(i);
    path += ".bin";
    auto data = reinterpret_cast<float *>(mindspore::lite::ReadFile(path.c_str(), &size));

    ptr[i] = (float *)malloc(sizeof(float) * size);
    ::memcpy(ptr[i], data, sizeof(float) * size);
  }

  int input_shape[] = {1, 28, 28, 9};
  auto output_data = new float[1 * 28 * 28 * 9];

  mindspore::kernel::FusedBatchNorm(ptr[0], ptr[1], ptr[2], ptr[3], ptr[4], input_shape,
                                    fused_batchnorm_param->epsilon_, output_data);

  printf("==================output data=================\n");
  for (int i = 0; i < 20; i++) {
    std::cout << output_data[i] << " ,";
  }
  std::cout << std::endl;

  std::string output_path = "./test_data/batchnorm/fusedBatchnorm_out.bin";
  lite::CompareOutput(output_data, output_path);

  for (int i = 0; i < 5; i++) {
    free(*(ptr + i));
  }
  delete[] output_data;
  MS_LOG(INFO) << "TestFusedBatchnormFp32 passed";
}
}  // namespace mindspore
