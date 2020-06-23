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

#ifndef ENTRY_LITE_GRAPH_H
#define ENTRY_LITE_GRAPH_H

#include "kernel/cpu/arm/lite_kernel.h"

namespace mindspore::device::cpu::arm {
class Graph {
 public:
  Graph();
  ~Graph();
  std::vector<kernel::cpu::arm::LiteKernel *> get_kernels() const;
  static Graph *CreateFromBuf(lite::GraphDef *graphDef);
  

protected:
  std::vector<kernel::cpu::arm::LiteKernel *> kernels;
};
}  // namespace mindspore::device::cpu::arm

#endif  // ENTRY_LITE_GRAPH_H
