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
#include "kernel/cpu/arm/fp32/concat.h"
#include "kernel/cpu/arm/optimized/optimized_op.h"
#include "kernel/cpu/arm/common/pack.h"
#include "kernel/cpu/arm/common/convolution_common.h"

namespace mindspore {
class TestConcatFp32 : public UT::Common {
 public:
  TestConcatFp32() {}
};

TEST_F(TestConcatFp32, Concat) {
  float **inputs = ;
  float *output_ptr = new float[64];
  int input_num = 2;
  int **input_shapes = ;
  int axis = 1;
  int *out_shape = new int[4];
  Concat(inputs, output_ptr, input_num, input_shapes, axis, out_shape);
  delete[] output_ptr;
  delete[] out_shape;
  delete input_shapes;
  delete inputs;
  MS_LOG(INFO) << "TestConvolutionFp16 Conv3x3 passed";
}
}  // namespace mindspore
