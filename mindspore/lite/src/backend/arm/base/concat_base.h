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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_BASE_CONCAT_BASE_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_BASE_CONCAT_BASE_H_

#include <vector>
#include <string>
#include <limits>
#include <unistd.h>
#ifdef ENABLE_ARM
#include <arm_neon.h>
#include <android/log.h>
#endif
#include "src/lite_kernel.h"
#include "ir/anf.h"
#include "include/context.h"
#include "src/backend/arm/opclib/concat.h"
#include "session/anf_runtime_algorithm.h"
#include "src/backend/arm/base/layout_transform.h"

using mindspore::lite::Context;

namespace mindspore::kernel {
namespace {
constexpr int kInputIndex = 0;
}  // namespace

class ConcatBaseCPUKernel : public LiteKernel {
 public:
  ConcatBaseCPUKernel(OpParameter *parameter, const std::vector<tensor::Tensor *> &inputs,
                           const std::vector<tensor::Tensor *> &outputs, const Context *ctx)
    : LiteKernel(parameter, inputs, outputs), ctx_(ctx), thread_count_(ctx->threadNum){
    concat_param_ = ((ConcatParameter *)opParameter);
  };
  ~ConcatBaseCPUKernel() = default;

  int Init() override;
  int ReSize() override { return 0; };
  int Run() override { return 0; };

 protected:
  int thread_count_;
  const Context *ctx_;
  ConcatParameter *concat_param_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_BASE_CONCAT_BASE_H_
