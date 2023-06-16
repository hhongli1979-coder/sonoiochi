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

#include "frontend/parallel/graph_util/depend_recv_grad.h"
#include <string>
#include <vector>
#include "frontend/optimizer/optimizer.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace parallel {
bool DependRecvGrad(const FuncGraphPtr &root, const opt::OptimizerPtr &optimizer) {
  auto fgs = root->manager()->func_graphs();
  for (const auto &fg : fgs) {
    for (const auto &n : FuncGraph::TopoSort(fg->get_return())) {
      MS_LOG(ERROR) << n->DebugString();
      if (n->isa<CNode>()) {
        MS_LOG(ERROR) << n->DebugString();
        auto input0 = n->cast<CNodePtr>()->input(0);
        if (n->DebugString().find("BpropMetaFuncGraphRpcRecv") != std::string::npos) {
          MS_LOG(ERROR) << "bprop rpc recv is " << input0->isa<ValueNode>() << " " << IsValueNode<FuncGraph>(input0)
                        << " " << input0->cast<ValueNodePtr>()->value()->isa<FuncGraph>() << " "
                        << input0->DebugString();
        }
      }
    }
  }
  return false;
}
}  // namespace parallel
}  // namespace mindspore
