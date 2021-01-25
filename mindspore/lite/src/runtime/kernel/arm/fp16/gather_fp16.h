/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_FP16_GATHER_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_FP16_GATHER_H_

#include <vector>
#include "nnacl/base/gather_base.h"
#include "include/errorcode.h"
#include "nnacl/gather_parameter.h"
#include "src/runtime/kernel/arm/fp32/gather_fp32.h"
#include "src/runtime/kernel/arm/fp16/common_fp16.h"

namespace mindspore::kernel {
class GatherFp16CPUKernel : public GatherCPUKernel {
 public:
  GatherFp16CPUKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                      const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx,
                      const mindspore::lite::PrimitiveC *primitive)
      : GatherCPUKernel(parameter, inputs, outputs, ctx, primitive) {}
  ~GatherFp16CPUKernel() = default;

  int ReSize() override;
  int Run() override;
  int DoGather(int task_id);

 private:
  float16_t *fp16_input_ptr = nullptr;
  int *indices_data_ = nullptr;
  int AssignIndicesData(bool isIndicesInt16, int indices_num, lite::Tensor *indices_tensor);
  void FreeTmpBuffer();
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_FP16_GATHER_H_
