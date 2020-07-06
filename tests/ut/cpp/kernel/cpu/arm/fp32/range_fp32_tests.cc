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
#include "mindspore/lite/src/backend/arm/opclib/range.h"

namespace mindspore {

class TestRangeFp32 : public UT::Common {
 public:
  TestRangeFp32() {}
};

TEST_F(TestRangeFp32, RangeFp32) {
  int start = 23;
  int limit = 500;
  int delta = 7;
  int size = (limit - start) / delta + 1;
  float *output = (float *)malloc(sizeof(float) * size);
  float *expect_output = (float *)malloc(sizeof(float) * size);

int index = 0;
  for(int i = start; i < limit; i+=delta){
    expect_output[index++] = (float)i;
  }

  Range(output, start, limit, delta);

  std::cout << "RangeOutput outout:\n";
  for (int i = 0; i < size; i++) {
    printf("%f ", output[i]);
  }

  for(int i = 0; i<size; i++){
    EXPECT_EQ(output[i], expect_output[i]);
  }
  
  free(output);
}

}  // namespace mindspore
