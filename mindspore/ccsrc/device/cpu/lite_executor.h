/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_DEVICE_LITE__KERNEL_RUNTIME_H_
#define MINDSPORE_CCSRC_DEVICE_LITE__KERNEL_RUNTIME_H_

#include <vector>
#include "kernel/lite_kernel.h"

namespace mindspore {
namespace device {
namespace cpu {
//vector<LiteKernel> Build(GraphDef) {}

int ExecuteKernel(std::vector<kernel::LiteKernel *> kernels) {
  for (auto kernel : kernels) {
    // malloc output
    // Launch
    // free input
  }
  return 0;
}

}  // namespace cpu
}  // namespace device
}  // namespace mindspore

#endif