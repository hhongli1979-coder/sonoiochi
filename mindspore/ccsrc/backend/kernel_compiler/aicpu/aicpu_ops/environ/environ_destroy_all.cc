/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "./environ_destroy_all.h"
#include <random>
#include <climits>
#include <vector>
#include <algorithm>
#include <string>
#include "mindspore/ccsrc/backend/kernel_compiler/aicpu/aicpu_ops/aicpu_sharder/aicpu_sharder.h"
#include "mindspore/ccsrc/backend/kernel_compiler/aicpu/aicpu_ops/common/tensor.h"

namespace aicpu {
uint32_t EnvironDestroyAllKernel::DoCompute() {
  AICPU_LOGI("Enter DoCompute.");
  return AICPU_KERNEL_STATE_SUCCESS;
}

uint32_t EnvironDestroyAllKernel::ParseKernelParam() {
  AICPU_LOGI("Enter ParseKernelParam.");
  return AICPU_KERNEL_STATE_SUCCESS;
}
}  // namespace aicpu

extern "C" {
__attribute__((visibility("default"))) uint32_t EnvironDestroyAll(void *param) {
  aicpu::EnvironDestroyAllKernel environDestroyAllKernel;
  return environDestroyAllKernel.Compute(param);
}
}