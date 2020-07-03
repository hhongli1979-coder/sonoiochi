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

#include "eltwise_fp32.h"
#include "csrc/runtime/runtime_api.h"

namespace mindspore {
namespace predict_c {
int EltwiseFp32::DoExecute(int tId) {
  auto input0Ptr = (float *)input0->GetData();
  auto outputPtr = (float *)output->GetData();
  int start = strideSize * tId;
  int realSize = strideSize;
  if (tId == scheduleNumber - 1) {
    realSize = elementSize - start;
  }
  if (realSize > 0) {
    proc(outputPtr + start, input0Ptr + start, (float *)input1->GetData() + start, realSize, 0, 0, 0, 1);
    // todo inputNum > 2
  }
  return RET_OK;
}

int EltwiseRun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto eltwise = (EltwiseFp32 *)cdata;
  eltwise->DoExecute(task_id);
  return RET_OK;
}

int EltwiseFp32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  PreExecute(inputs, outputs);

  MS_ASSERT(inputs.size() == 2);
  input0 = inputs[0];
  input1 = inputs[1];
  output = outputs[0];

  switch (eltwiseMode) {
    case EltwiseMode_PROD:
      proc = MSMatrixProdCommon;
      break;
    case EltwiseMode_SUM:
      proc = MSMatrixAddCommon;
      break;
    case EltwiseMode_MAXIMUM:
      // todo proc = MSMatrixMaxCommon;
      break;
    default:
      MS_LOGE("invalid eltwise mode!");
      return RET_ERROR;
  }

  elementSize = input0->GetElementSize();
  MS_ASSERT(output->GetElementSize() == elementSize);

  strideSize = elementSize / threadCount;
  strideSize = UP_DIV(strideSize, 4) * 4;
  if (strideSize > 0) {
    scheduleNumber = UP_DIV(elementSize, strideSize);
  }

  auto ret = LiteBackendParallelLaunch(EltwiseRun, this, scheduleNumber);
  if (ret != RET_OK) {
    return ret;
  }

  PostExecute(inputs, outputs);
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
