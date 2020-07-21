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

#include "addn_fp32.h"
#include "csrc/runtime/runtime_api.h"

namespace mindspore {
namespace predict_c {

int AddNFp32::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  input_size_ = inputs.size();
  if (input_size_ < 2) {
    MS_LOGE("input nums for addn is invalid : %d", input_size_)
    return RET_ERROR;
  }

  for (int i = 0; i < input_size_; i++) {
    if (!outputs[0]->CompareShape(*inputs[i])) {
      MS_LOGE("No.%d input shape is invalid!", i);
      return RET_ERROR;
    }
  }

  element_size_ = inputs[0]->GetElementSize();
  run_format_ = inputs[0]->GetFormat();
  element_c4_ = UP_DIV(element_size_, FP32_CAL_STEP);
  thread_stride_ = UP_DIV(element_c4_, thread_count_);
  return RET_OK;
}

int AddNFp32::DoExecute(int task_id) {
  auto block_size = MSMIN(thread_stride_ * FP32_CAL_STEP, element_size_ - task_id * thread_stride_ * FP32_CAL_STEP);
  auto block_c4 = block_size - block_size % FP32_CAL_STEP;

  auto out = out_ptr + task_id * thread_stride_ * FP32_CAL_STEP;
  auto in1 = in_ptr1 + task_id * thread_stride_ * FP32_CAL_STEP;
  auto in2 = in_ptr2 + task_id * thread_stride_ * FP32_CAL_STEP;

  for (int index = 0; index < block_c4; index += FP32_CAL_STEP) {
#ifdef MS_USE_NEON
    float32x4_t vout;
    float32x4_t vin1 = vld1q_f32(in1);
    float32x4_t vin2 = vld1q_f32(in2);
    vout = vaddq_f32(vin1, vin2);
    vst1q_f32(out, vout);
#else
    out[0] = in1[0] + in2[0];
    out[1] = in1[1] + in2[1];
    out[2] = in1[2] + in2[2];
    out[3] = in1[3] + in2[3];
#endif
    out += FP32_CAL_STEP;
    in1 += FP32_CAL_STEP;
    in2 += FP32_CAL_STEP;
  }

  for (int index = 0; index < block_size - block_c4; index++) {
    out[index] = in1[index] + in2[index];
  }
  return RET_OK;
}

int AddNRun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto addn = (AddNFp32 *)cdata;
  addn->DoExecute(task_id);
  return RET_OK;
}

int AddNFp32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  PreExecute(inputs, outputs, run_format_);

  in_ptr1 = (float *)inputs[0]->GetData();
  in_ptr2 = (float *)inputs[1]->GetData();
  out_ptr = (float *)outputs[0]->GetData();
  LiteBackendParallelLaunch(AddNRun, this, thread_count_);

  for (int i = 2; i < input_size_; i++) {
    in_ptr1 = out_ptr;
    in_ptr2 = (float *)inputs[i]->GetData();
    LiteBackendParallelLaunch(AddNRun, this, thread_count_);
  }

  PostExecute(inputs, outputs, run_format_);
  return RET_OK;
}

}  // namespace predict_c
}  // namespace mindspore