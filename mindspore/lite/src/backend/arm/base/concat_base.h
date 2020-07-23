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
#include "src/lite_kernel.h"
#include "src/backend/arm/opclib/concat.h"
#include "src/backend/arm/base/layout_transform.h"

using mindspore::lite::Context;

namespace mindspore::kernel {
class ConcatBaseCPUKernel : public LiteKernel {
 public:
  ConcatBaseCPUKernel(OpParameter *parameter, const std::vector<tensor::Tensor *> &inputs,
                      const std::vector<tensor::Tensor *> &outputs, const Context *ctx)
      : LiteKernel(parameter, inputs, outputs),
        ctx_(ctx),
        thread_count_(ctx->threadNum),
        need_convert_format_(false),
        convert_functions_(inputs_.size(), nullptr),
        packed_inputs_(inputs_.size(), nullptr) {
    concat_param_ = reinterpret_cast<ConcatParameter *>(opParameter);
  };
  virtual ~ConcatBaseCPUKernel() {
    for (size_t i = 0; i < packed_inputs_.size(); ++i) {
      if (packed_inputs_[i] != nullptr) {
        free(packed_inputs_[i]);
        packed_inputs_[i] = nullptr;
      }
    }
  }

  int Init() override;
  int ReSize() override { return 0; };
  int Run() override { return 0; };

 protected:
  bool need_convert_format_;
  int thread_count_;
  const Context *ctx_;
  ConcatParameter *concat_param_;
  std::vector<LayoutConvertor> convert_functions_;
  std::vector<float *> packed_inputs_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_BASE_CONCAT_BASE_H_
