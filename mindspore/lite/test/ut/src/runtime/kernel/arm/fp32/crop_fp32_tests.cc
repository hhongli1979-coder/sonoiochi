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
#include "src/common/file_utils.h"
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/crop.h"

namespace mindspore {

class CropTestFp32 : public mindspore::Common {
 public:
  CropTestFp32() = default;
};

TEST_F(CropTestFp32, CropTest1) {
  float input[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  const int out_size = 2;
  float expect_out[out_size] = {8, 16};

  float output[out_size];
  int in_shape[4] = {2, 2, 2, 2};
  int out_shape[4] = {2, 1, 1, 1};
  CropParameter crop_param;
  crop_param.axis_ = 1;
  crop_param.offset_[0] = 1;
  crop_param.offset_[1] = 1;
  crop_param.offset_[2] = 1;
  Crop4D(input, output, in_shape, out_shape, &crop_param);
  for (int i = 0; i < out_size; ++i) {
    std::cout << output[i] << " ";
  }
  std::cout << "\n";
  CompareOutputData(output, expect_out, out_size, 0.000001);
}

TEST_F(CropTestFp32, CropTest2) {
  float input[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  const int out_size = 4;
  float expect_out[out_size] = {13, 14, 15, 16};

  float output[out_size];
  int in_shape[4] = {2, 2, 2, 2};
  int out_shape[4] = {1, 1, 2, 2};
  CropParameter crop_param;
  crop_param.axis_ = 0;
  crop_param.offset_[0] = 1;
  crop_param.offset_[1] = 1;
  crop_param.offset_[2] = 0;
  crop_param.offset_[3] = 0;
  Crop4D(input, output, in_shape, out_shape, &crop_param);
  for (int i = 0; i < out_size; ++i) {
    std::cout << output[i] << " ";
  }
  std::cout << "\n";
  CompareOutputData(output, expect_out, out_size, 0.000001);
}

TEST_F(CropTestFp32, CropTest3) {
  float input[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  const int out_size = 8;
  float expect_out[out_size] = {2, 4, 6, 8, 10, 12, 14, 16};

  float output[out_size];
  int in_shape[4] = {2, 2, 2, 2};
  int out_shape[4] = {2, 2, 2, 1};
  CropParameter crop_param;
  crop_param.axis_ = 3;
  crop_param.offset_[0] = 1;
  Crop4D(input, output, in_shape, out_shape, &crop_param);
  for (int i = 0; i < out_size; ++i) {
    std::cout << output[i] << " ";
  }
  std::cout << "\n";
  CompareOutputData(output, expect_out, out_size, 0.000001);
}

}  // namespace mindspore
