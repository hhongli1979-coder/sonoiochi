/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_BACKEND_GRAPH_COMPILER_PYNATIVE_BPROP_GRAPH_COMPILER_H_
#define MINDSPORE_MINDSPORE_CCSRC_BACKEND_GRAPH_COMPILER_PYNATIVE_BPROP_GRAPH_COMPILER_H_

#include <utility>
#include "runtime/graph_scheduler/graph_compiler.h"

namespace mindspore {
namespace runtime {
class BACKEND_EXPORT BpropGraphCompiler : public GraphCompiler {
 public:
  BpropGraphCompiler() : GraphCompiler() {}
  ~BpropGraphCompiler() override = default;

  GraphId CompileGraph(const GraphSegmentPtr &segment,
                       const std::pair<AnfNodePtrList, AnfNodePtrList> &io_nodes,
                       const DeviceContext *device_context, device::RunMode run_mode) override;
  GraphId CompileGraph(const KernelGraphPtr &kernel_graph, const DeviceContext *device_context) override;
};
}  // namespace runtime
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_BACKEND_GRAPH_COMPILER_PYNATIVE_BPROP_GRAPH_COMPILER_H_
