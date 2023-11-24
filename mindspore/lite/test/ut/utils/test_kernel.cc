/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#define USE_DEPRECATED_API
#include <memory>
#include "src/common/log_adapter.h"
#include "test/ut/utils/test_kernel.h"

namespace mindspore {
namespace {
enum CalcType { Add = 0, Sub = 1, Mul = 2, Div = 3 };
int DoArithmeticCompute(std::vector<infer::abstract::Tensor *> inputs, std::vector<infer::abstract::Tensor *> outputs,
                        const CalcType calc_type) {
  auto input1 = inputs.at(0);
  auto input2 = inputs.at(0);
  auto output = outputs.at(0);
  MS_ASSERT(input1 != nullptr);
  MS_ASSERT(input2 != nullptr);
  MS_ASSERT(output != nullptr);

  auto *data1 = input1->data();
  auto *data2 = input2->data();
  auto *out_data = output->data();
  MS_ASSERT(data1 != nullptr);
  MS_ASSERT(data2 != nullptr);
  MS_ASSERT(out_data != nullptr);

  auto type = input1->data_type();
  auto elem_size = input1->ElementsNum();
  // for test only support int32 & float32
  if (type == kNumberTypeFloat32) {
    auto *fp32_data1 = static_cast<float *>(data1);
    auto *fp32_data2 = static_cast<float *>(data2);
    auto *fp32_out_data = static_cast<float *>(out_data);
    for (int64_t i = 0; i < elem_size; ++i) {
      switch (calc_type) {
        case Add: {
          fp32_out_data[i] = fp32_data1[i] + fp32_data2[i];
          break;
        }
        case Sub: {
          fp32_out_data[i] = fp32_data1[i] - fp32_data2[i];
          break;
        }
        case Mul: {
          fp32_out_data[i] = fp32_data1[i] * fp32_data2[i];
          break;
        }
        case Div: {
          fp32_out_data[i] = fp32_data1[i] / fp32_data2[i];
          break;
        }
          default { return lite::RET_NOT_SUPPORT; }
      }
    }
    return lite::RET_OK;
  }
  
  if (type == kNumberTypeInt32) {
    auto *int32_data1 = static_cast<int32_t *>(data1);
    auto *int32_data2 = static_cast<int32_t *>(data2);
    auto *int32_out_data = static_cast<int32_t *>(out_data);
    for (int64_t i = 0; i < elem_size; ++i) {
      switch (calc_type) {
        case Add: {
          int32_out_data[i] = int32_data1[i] + int32_data2[i];
          break;
        }
        case Sub: {
          int32_out_data[i] = int32_data1[i] - int32_data2[i];
          break;
        }
        case Mul: {
          int32_out_data[i] = int32_data1[i] * int32_data2[i];
          break;
        }
        case Div: {
          int32_out_data[i] = int32_data1[i] / int32_data2[i];
          break;
        }
          default { return lite::RET_NOT_SUPPORT; }
      }
    }
    return lite::RET_OK;
  }
}
}  // namespace
int TestArithmeticKernel::Prepare() {
  // for test prepare need do nothing
  return lite::RET_OK;
}

int TestArithmeticKernel::Resize() {
  // for test prepare need do nothing
  return lite::RET_OK;
}

int TestArithmeticKernel::Execute() {
  // thie class should not implement execute
  return lite::RET_NOT_SUPPORT;
}

int TestAddKernel::Execute() { return DoArithmeticCompute(inputs_, outputs_, Add); }

int TestSubKernel::Execute() { return DoArithmeticCompute(inputs_, outputs_, Sub); }

int TestMulKernel::Execute() { return DoArithmeticCompute(inputs_, outputs_, Mul); }

int TestDivKernel::Execute() { return DoArithmeticCompute(inputs_, outputs_, Div); }
}  // namespace mindspore
