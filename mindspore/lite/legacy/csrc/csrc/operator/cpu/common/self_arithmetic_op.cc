/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "self_arithmetic_op.h"
#include "csrc/runtime/runtime_api.h"

namespace mindspore {
namespace predict_c {

int SelfArithmeticFp32Run(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto op = (OpSelfArithmetic<float> *)cdata;
  op->DoCalculate(task_id);
  return RET_OK;
}

int SelfArithmeticUint8Run(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto op = (OpSelfArithmetic<uint8_t> *)cdata;
  op->DoCalculate(task_id);
  return RET_OK;
}

}  // namespace predict_c
}  // namespace mindspore
