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

#include "rsqrt_fp32.h"
#include "csrc/op_registry.h"
#include "csrc/runtime/runtime_api.h"

using namespace std;
namespace mindspore {
namespace predict_c {
RsqrtFp32::RsqrtFp32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc)
    : OpRsqrt(inputs, outputs, opDef, ctx, desc) {
  thread_count_ = std::max(ctx->threadNum, 1);
}

int RsqrtFp32::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kRsqrtInputNum) {
    MS_LOGE("The number of input for Rsqrt must be %u, nodeName: %s", kRsqrtInputNum, name.c_str());
    return RET_ERROR;
  }
  if (outputs.size() != kRsqrtOutputNum) {
    MS_LOGE("The number of output for Rsqrt must be %u, nodeName: %s", kRsqrtOutputNum, name.c_str());
    return RET_ERROR;
  }
  Tensor *inTensor = inputs.front();
  Tensor *outTensor = outputs.front();
  MS_ASSERT(inTensor != nullptr);
  MS_ASSERT(outTensor != nullptr);

  auto inputFormat = inTensor->GetFormat();
  if (inputFormat == Format_NC4HW4) {
    MS_LOGE("Format NC4HW4 is not support");
    return RET_ERROR;
  }

  auto inputDataType = inTensor->GetDataType();
  if (inputDataType != DataType_DT_FLOAT) {
    MS_LOGE("DataType %d is not support", inputDataType);
    return RET_ERROR;
  }

  outTensor->SetDataType(inTensor->GetDataType());
  outTensor->SetFormat(inTensor->GetFormat());
  outTensor->SetDims(inTensor->GetDims());
  return RET_OK;
}

int RsqrtFp32::DoExecute(int task_id) {
  int realDstCount = MSMIN(data_size_ - task_id * thread_stride_, thread_stride_);
  float *curInputData = input_ptr_ + task_id * thread_stride_;
  float *curOutputData = output_ptr_ + task_id * thread_stride_;

  for (int i = 0; i < realDstCount; i++) {
    if (curInputData[i] < 0) {
      MS_LOGE("input of rsqrt is less than 0.");
      return RET_ERROR;
    }
    curOutputData[i] = 1.f / sqrt(curInputData[i]);
  }
  return RET_OK;
}

int RsqrtRun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto rsqrt = (RsqrtFp32 *)cdata;
  rsqrt->DoExecute(task_id);
  return RET_OK;
}

int RsqrtFp32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == kRsqrtInputNum);
  MS_ASSERT(outputs.size() == kRsqrtOutputNum);
  Tensor *inTensor = inputs.front();
  Tensor *outTensor = outputs.front();
  MS_ASSERT(inTensor->GetData() != nullptr);
  MS_ASSERT(outTensor->GetData() != nullptr);

  input_ptr_ = (float *)inTensor->GetData();
  output_ptr_ = (float *)outTensor->GetData();
  thread_stride_ = UP_DIV(data_size_, thread_count_);


  auto ret = LiteBackendParallelLaunch(RsqrtRun, this, thread_count_);

  return ret;
}
}  // namespace predict_c
}  // namespace mindspore
