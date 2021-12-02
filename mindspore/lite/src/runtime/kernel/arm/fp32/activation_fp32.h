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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_FP32_ACTIVATION_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_FP32_ACTIVATION_H_

#include <vector>
#include "src/inner_kernel.h"
#include "nnacl/fp32/activation_fp32.h"

namespace mindspore::kernel {
class ActivationCPUKernel : public InnerKernel {
 public:
  typedef int (*ActivationFun)(const float *src, int length, float *dst, ActivationParameter *param);
  typedef int (*ActivationFunInt)(const int32_t *src, int length, int32_t *dst, ActivationParameter *param);
#ifdef ENABLE_FP16
  typedef int (*ActivationFunFp16)(const float16_t *src, int length, float16_t *dst, ActivationParameter *param);
#endif
  typedef struct {
    int act_type_;
    ActivationFun func_;
    ActivationFunInt int_func_;
#ifdef ENABLE_FP16
    ActivationFunFp16 fp16_func_;
#endif
  } ACTIVATION_FUNC_INFO;

  ActivationCPUKernel(OpParameter *param, const std::vector<lite::Tensor *> &inputs,
                      const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : InnerKernel(param, inputs, outputs, ctx) {
    param_ = reinterpret_cast<ActivationParameter *>(param);
  }
  ~ActivationCPUKernel() override = default;

  int Prepare() override;
  int ReSize() override;
  int Run() override;
  int DoActivation(int task_id);

 private:
  ActivationParameter *param_;
  ActivationFun act_fun_ = nullptr;
  ActivationFunInt int_act_fun_ = nullptr;
#ifdef ENABLE_FP16
  ActivationFunFp16 fp16_act_fun_ = nullptr;
#endif
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_FP32_ACTIVATION_H_
