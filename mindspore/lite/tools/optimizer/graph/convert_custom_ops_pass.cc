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
#include "tools/optimizer/graph/convert_custom_ops_pass.h"
#include "tools/lite_exporter/fetch_content.h"
#include "tools/optimizer/common/format_utils.h"
#include "ops/custom.h"

namespace mindspore::opt {
constexpr auto kMapTensorGetIndex = 2;
AnfNodePtr ConvertCustomOpsPass::CreateCustomOp(const FuncGraphPtr func_graph, const CNodePtr &cnode) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, nullptr);
  MS_CHECK_TRUE_RET(cnode != nullptr, nullptr);
  std::vector<AnfNodePtr> inputs;
  inputs.clear();
  auto map_param_node = cnode->input(1);  // map_param, m
  MS_CHECK_TRUE_RET(map_param_node != nullptr, nullptr);
  auto map_tensor = map_param_node->cast<ParameterPtr>()->default_param()->cast<mindspore::tensor::MapTensorPtr>();
  std::vector<std::string> tensor_name = {"_key", "_value", "_status"};
  int i = 0;
  for (const auto &tensor_info : {map_tensor->key_tensor(), map_tensor->value_tensor(), map_tensor->status_tensor()}) {
    if (tensor_info == nullptr) {
      MS_LOG(ERROR) << "default data is not tensor::Tensor.";
      return nullptr;
    }
    auto param_node_new =
      BuildParameterNode(func_graph, tensor_info, map_param_node->fullname_with_scope() + tensor_name[i]);
    if (param_node_new == nullptr) {
      MS_LOG(ERROR) << "BuildParameterNode failed.";
      return nullptr;
    }
    inputs.emplace_back(param_node_new);
    i++;
  }
  inputs.emplace_back(cnode->input(kMapTensorGetIndex));

  auto primc = std::make_shared<ops::Custom>();
  if (primc == nullptr) {
    return nullptr;
  }
  auto primc_c = primc->GetPrim();
  if (primc_c == nullptr) {
    return nullptr;
  }
  primc->set_type("MapTensorGet");

  auto custom_cnode = func_graph->NewCNode(primc_c, inputs);
  custom_cnode->set_fullname_with_scope(cnode->fullname_with_scope());
  custom_cnode->set_abstract(cnode->abstract()->Clone());
  return custom_cnode;
}

bool ConvertCustomOpsPass::Run(const FuncGraphPtr &func_graph) {
  MS_ASSERT(func_graph != nullptr);
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_RET(manager != nullptr, false);
  auto node_list = TopoSort(func_graph->get_return());
  auto status = lite::RET_NO_CHANGE;
  for (auto &node : node_list) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    if (CheckPrimitiveType(node, prim::kPrimMapTensorGet)) {
      auto cnode = node->cast<CNodePtr>();
      auto custom_cnode = CreateCustomOp(func_graph, cnode);
      if (custom_cnode == nullptr) {
        MS_LOG(ERROR) << "Failed to create custom op.";
        return false;
      }
      status = manager->Replace(node, custom_cnode) ? RET_OK : RET_ERROR;
    }
    if (status != lite::RET_NO_CHANGE && status != lite::RET_OK) {
      MS_LOG(ERROR) << "Failed to run cast elimination pass.";
      return false;
    }
  }
  return true;
}
}  // namespace mindspore::opt
