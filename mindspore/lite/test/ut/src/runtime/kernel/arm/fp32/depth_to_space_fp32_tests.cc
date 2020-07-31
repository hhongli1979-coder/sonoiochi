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
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/depth_to_space.h"

namespace mindspore {

class DepthToSpaceTestFp32 : public mindspore::Common {
 public:
  DepthToSpaceTestFp32() {};
};

TEST_F(DepthToSpaceTestFp32, DepthToSpaceTest1) {
  float input[16] = {1, 2, 10, 20, 5, 6, 3, 8, 18, 10, 11, 55, 3, 4, 15, 25};
  const int out_size = 16;
  float expect_out[out_size] = {1, 2, 5, 6, 10, 20, 3, 8, 18, 10, 3, 4, 11, 55, 15, 25};

  float output[out_size];
  int in_shape[4] = {1, 2, 2, 4};
  int out_shape[4] = {1, 4, 4, 1};
  DepthToSpaceForNHWC((const float *)input, output, in_shape, out_shape, 4, 2);
  for (int i = 0; i < out_size; ++i) {
    std::cout << output[i] << " ";
  }
  std::cout << "\n";
  CompareOutputData(output, expect_out, out_size, 0.000001);
}

}  // namespace mindspore
