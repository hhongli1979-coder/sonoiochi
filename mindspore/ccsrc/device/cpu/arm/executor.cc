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

#include "device/cpu/arm/executor.h"

namespace mindspore::device {


int ExecuteKernels(const Graph &graph, Allocator *allocator) {
  // todo support multi-subgraph
  MS_ASSERT(1 <= graph.GetSubgraphs().size());
  auto *subGraph = graph.GetSubgraphs().front();
  MS_ASSERT(nullptr != subGraph);
  auto &inputs = subGraph->GetInputs();
  for (auto *tensor : inputs) {
    if (nullptr == tensor->Data()) {
      MS_LOG(ERROR) << "input tensor data has not inited";
      return -1;
    }
  }

  for (auto *kernel : subGraph->GetKernels()) {
    MS_ASSERT(nullptr != kernel);
    auto &outputs = kernel->GetOutputs();
    for (auto *output : outputs) {
      MS_ASSERT(nullptr != output);
      output->MallocData(allocator);
    }
    auto ret = kernel->Run();
    if (0 != ret) {
      MS_LOG(ERROR) << "InferShape kernel failed, name: " << kernel->name()
                    << ", type: " << kernel->type_str();
      return ret;
    }
    // todo free input
  }
  return 0;
}
}  // namespace mindspore::device