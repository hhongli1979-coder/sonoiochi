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

#ifndef MINDSPORE_LITE_SRC_NPU_FUSION_H_
#define MINDSPORE_LITE_SRC_NPU_FUSION_H_
#include "src/lite_kernel.h"
#include "src/ops/primitive_c.h"
namespace mindspore::lite {
class NPUFusion {
 public:
  NPUFusion(std::vector<kernel::LiteKernel *> *dst_kernels) { kernels = dst_kernels; }
  ~NPUFusion() = default;
  int Fusion();

 protected:
  int ConcatFusion(kernel::LiteKernel *kernel);
  int AddFusion(kernel::LiteKernel *kernel);
  int FormatFusion(kernel::LiteKernel *kernel);
  void UpdatePreKernels(kernel::LiteKernel *kernel);
  void UpdatePostKernels(kernel::LiteKernel *kernel);
 private:
  std::vector<kernel::LiteKernel *> *kernels;
};
}  // namespace mindspore::lite
#endif  // MINDSPORE_LITE_SRC_NPU_FUSION_H_
