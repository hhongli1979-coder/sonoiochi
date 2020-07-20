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
#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_RESIZE_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_RESIZE_H_

#include "src/lite_kernel.h"
#include "src/backend/arm/opclib/resize.h"
#include "src/backend/arm/base/layout_transform.h"

using mindspore::schema::PrimitiveType_Resize;
using mindspore::schema::ResizeMethod;

namespace mindspore::kernel {
class ResizeCPUKernel : public LiteKernel {
 public:
  ResizeCPUKernel(OpParameter *parameter, const std::vector<tensor::Tensor *> &inputs,
                  const std::vector<tensor::Tensor *> &outputs, const lite::Context *ctx)
      : LiteKernel(parameter, inputs, outputs), context_(ctx) {}

  ~ResizeCPUKernel() {
    if (input_data_ != nullptr) {
      free(input_data_);
      input_data_ = nullptr;
    }
  }

  int Init() override;
  int ReSize() override { return 0; };
  int Run() override;

 protected:
  const lite::Context *context_;

 private:
  ResizeMethod method_;
  long new_height_;
  long new_width_;
  bool align_corners_;
  bool preserve_aspect_ratio;
  float *input_data_ = nullptr;
  LayoutConvertor layout_convertor_ = nullptr;

 private:
  int pid_ = 0;
  int thread_num_ = 1;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_RESIZE_H_
