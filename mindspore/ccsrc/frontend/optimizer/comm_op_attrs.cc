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

#include "frontend/optimizer/comm_op_attrs.h"
#include <memory>
#include <vector>
#include <string>
#include <algorithm>
#include <iostream>
#include "frontend/parallel/ops_info/ops_utils.h"
#include "frontend/parallel/device_manager.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
void CommOpAttrs(const FuncGraphPtr &graph) {
  if (parallel::g_device_manager == nullptr) {
    return;
  }
  MS_EXCEPTION_IF_NULL(graph);
  AnfNodePtr return_node = graph->get_return();
  MS_EXCEPTION_IF_NULL(return_node);
  std::vector<AnfNodePtr> all_nodes = DeepScopedGraphSearch(return_node);
  for (auto &node : all_nodes) {
    MS_EXCEPTION_IF_NULL(node);
    if (!node->isa<CNode>()) {
      continue;
    }
    auto primitive = GetCNodePrimitive(node);
    if (primitive == nullptr) {
      continue;
    }
    if (!common::AnfAlgo::IsCommunicationOp(node)) {
      continue;
    }
    auto comm_prim = common::AnfAlgo::GetCNodePrimitive(node);
    std::string group_name = "";
    if (comm_prim->HasAttr(parallel::GROUP)) {
      group_name = GetValue<std::string>(comm_prim->GetAttr(parallel::GROUP));
    }
    std::vector<unsigned int> rank_list = {};
    auto long_rank_list = parallel::g_device_manager->FindRankListByHashName(group_name);
    (void)std::transform(long_rank_list.begin(), long_rank_list.end(), std::back_inserter(rank_list),
                         [](int64_t d) -> unsigned int { return IntToUint(LongToInt(d)); });
    (void)comm_prim->AddAttr(kAttrGroupRankIds, MakeValue<std::vector<unsigned int>>(rank_list));
    std::cout << node->fullname_with_scope() << ":" << "[";
    unsigned int rank_list_size = rank_list.size();
    for (unsigned int i = 0; i < rank_list_size; i++) {
        if (i == rank_list_size - 1) {
            std::cout << rank_list[i];
        } else {
            std::cout << rank_list[i] << " ";
        }
    }
    std::cout << "]";
    if (!node->isa<CNode>()) {
        std::cout << std::endl;
        return;
    }

    std::vector<int64_t> inputNodeShape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, 0);
    unsigned int inputNodeShapeSize = inputNodeShape.size();
    std::cout << "-" << "[";
    TypeId inputNodeDtype = common::AnfAlgo::GetPrevNodeOutputInferDataType(node, 0);
    std::cout << inputNodeDtype << ",";
    std::cout << "(";
    for (unsigned int i = 0; i < inputNodeShapeSize; i++) {
        if (i == inputNodeShapeSize - 1) {
            std::cout << inputNodeShape[i];
        } else {
            std::cout << inputNodeShape[i] << ",";
        }
    }
    std::cout << ")";
    std::cout << "]";

    std::vector<int64_t> outputNodeShape = common::AnfAlgo::GetOutputInferShape(node, 0);
    unsigned int outputNodeShapeSize = outputNodeShape.size();
    std::cout << "-" << "[";
    TypeId outputNodeDtype = common::AnfAlgo::GetOutputInferDataType(node, 0);
    std::cout << outputNodeDtype << ",";
    std::cout << "(";
    for (unsigned int i = 0; i < outputNodeShapeSize; i++) {
        if (i == outputNodeShapeSize - 1) {
            std::cout << outputNodeShape[i];
        } else {
            std::cout << outputNodeShape[i] << ",";
        }
    }
    std::cout << ")";
    std::cout << "]";
    std::cout << std::endl;
  }
}
}  // namespace opt
}  // namespace mindspore
