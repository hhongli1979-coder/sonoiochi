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

#include "activation_fp32.h"
#include "csrc/runtime/runtime_api.h"
#include "common/op_func_comm.h"

namespace mindspore {
namespace predict_c {
int ActivationFp32::DoExecute(const int thread_id) {
  auto start_index = thread_id * thread_stride_;
  auto data_size = MSMIN(thread_stride_, total_count_ - thread_stride_ * thread_id);
  if (data_size <= 0) {
      return RET_OK;
  }

  if (activation_type_ == ActivationType_SIGMOID) {
    auto in_ptr = input_ptr_ + start_index;
    auto out_ptr = output_ptr_ + start_index;
    MSExp(out_ptr, in_ptr, data_size);

    for (int i = 0; i < data_size; ++i) {
      out_ptr[i] = 1.0f / (1.0f + out_ptr[i]);
    }
    return RET_OK;
  }

  if (activation_type_ == ActivationType_RELU) {
    for (int i = start_index; i < total_count_; i++) {
      output_ptr_[i] = MSMAX(input_ptr_[i], 0.f);
    }
    return RET_OK;
  }

  if (activation_type_ == ActivationType_RELU6) {
    for (int i = start_index; i < total_count_; i++) {
      if (input_ptr_[i] < 0) {
        output_ptr_[i] = 0.f;
      } else {
        output_ptr_[i] = MSMIN(input_ptr_[i], 6.f);
      }
    }
    return RET_OK;
  }

  if (activation_type_ == ActivationType_HSWISH) {
    float relu6Out;
    for (int i = start_index; i < total_count_; i++) {
      if (input_ptr_[i] < 0) {
        relu6Out = 0.f;
      } else {
        relu6Out = MSMIN(input_ptr_[i], 6.f);
      }
      output_ptr_[i] = relu6Out * input_ptr_[i] * (input_ptr_[i] + 3) / 6;
    }
  }

  if (activation_type_ == ActivationType_HSIGMOID) {
    for (int i = start_index; i < total_count_; i++) {
      if (input_ptr_[i] <= 0.0f) {
        output_ptr_[i] = 0.0f;
      } else if (input_ptr_[i] >= 1.0f) {
        output_ptr_[i] = 1.0f;
      } else {
        output_ptr_[i] = (input_ptr_[i] + 1) / 2;
      }
    }
  }

  MS_LOGW("Unsupport float activation type : %d for inner op", activation_type_);
  return RET_ERROR;
}

int ActivationRun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto activation = (ActivationFp32 *)cdata;
  auto ret = activation->DoExecute(task_id);
  return ret;
}

int ActivationFp32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_LOGD("ActivationFp32::Execute %d", activation_type_);
  auto cur_format = inputs[0]->GetFormat();
  auto status = PreExecute(inputs, outputs, cur_format);
  if (status != RET_OK) {
    MS_LOGE("PreExecute failed: %d", status);
    return status;
  }

  input_ptr_ = (float *)inputs[0]->GetData();
  output_ptr_ = (float *)outputs[0]->GetData();
  total_count_ = inputs[0]->GetElementSize();
  thread_stride_ = UP_DIV(total_count_, thread_count_);

  auto ret = LiteBackendParallelLaunch(ActivationRun, this, thread_count_);
  if (ret != RET_OK) {
    return RET_ERROR;
  }

  status = PostExecute(inputs, outputs, cur_format);
  if (status != RET_OK) {
    MS_LOGE("PostExecute failed: %d", status);
    return status;
  }
  return RET_OK;
};
}  // namespace predict_c
}  // namespace mindspore