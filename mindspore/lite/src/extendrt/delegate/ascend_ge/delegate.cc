/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "src/extendrt/delegate/ascend_ge/delegate.h"
#include <vector>
#include <string>
#include <memory>
#include "src/extendrt/delegate/ascend_ge/ops/ascend_ge_subgraph.h"
#include "src/extendrt/delegate/ascend_ge/kernels/ascend_ge_subgraph_kernel.h"
#include "src/extendrt/delegate/ops/copy.h"
#include "src/extendrt/delegate/factory.h"
#include "src/extendrt/graph_compiler/anfnode_tensor_adapter.h"
#include "src/extendrt/utils/func_graph_utils.h"
#include "ir/func_graph_cloner.h"

namespace mindspore {
constexpr auto kAscendGEProvider = "ascend_ge";
constexpr auto kIsAdapted = "is_adapted";

void AscendGEDelegate::ReplaceNodes(const std::shared_ptr<FuncGraph> &graph) {
  // The funcgraph will only adapted once while running parallel.
  bool is_adapted = graph->has_attr(kIsAdapted) && GetValue<bool>(graph->get_attr(kIsAdapted));
  if (is_adapted) {
    MS_LOG(INFO) << "funcgraph already be adapterd by GEDelegate.";
    return;
  }

  auto subgraph = BasicClone(graph);
  if (subgraph == nullptr) {
    MS_LOG(INFO) << "Clone funcgraph failed, Ascend GE delegate will take no effect.";
    return;
  }
  auto old_cnode = graph->output();
  if (old_cnode == nullptr) {
    MS_LOG(INFO) << "Get funcgraph output cnode failed, Ascend GE delegate will take no effect.";
    return;
  }

  auto func_type = subgraph->get_attr(kAttrFuncType);
  auto is_data_flow_graph = func_type != nullptr && GetValue<std::string>(func_type) == kDataFlowGraphType;
  if (!is_data_flow_graph && GeUtils::AdaptGraph(subgraph) != kSuccess) {
    MS_LOG(EXCEPTION) << "Adapter graph failed and graph can not be restored.";
  }

  auto subgraph_node = std::make_shared<ops::AscendGESubgraph>(subgraph);
  auto new_cnode = graph->NewCNode(subgraph_node->GetPrim(), graph->get_inputs());
  auto manager = Manage(graph);
  if (manager == nullptr) {
    MS_LOG(EXCEPTION) << "Get funcgraph manager failed and graph can not be restored.";
  }
  if (!manager->Replace(old_cnode, new_cnode)) {
    MS_LOG(EXCEPTION) << "Replace graph failed and graph can not be restored.";
  }
  graph->set_attr(kIsAdapted, MakeValue(true));
  return;
}

bool AscendGEDelegate::IsDelegateNode(const std::shared_ptr<AnfNode> &node) {
  auto cnode = node->cast<CNodePtr>();
  if (cnode == nullptr) {
    return false;
  }
  auto ge_subgraph_prim = std::make_shared<Primitive>(ops::kNameAscendGESubgraph);
  if (IsPrimitiveCNode(cnode, ge_subgraph_prim)) {
    return true;
  }
  auto copy_prim = std::make_shared<Primitive>(ops::kNameCopy);
  if (IsPrimitiveCNode(cnode, copy_prim)) {
    auto prim = GetCNodePrimitive(cnode);
    if (prim == nullptr) {
      return false;
    }
    auto value_ptr = prim->GetAttr(ops::kCopyProvider);
    if (value_ptr == nullptr) {
      return false;
    }
    if (GetValue<std::string>(value_ptr) == kAscendGEProvider) {
      return true;
    }
  }
  return false;
}

namespace {
inline void FreeTensors(std::vector<InferTensor *> *tensors) {
  if (MS_UNLIKELY(tensors == nullptr)) {
    return;
  }
  for (auto &tensor : *tensors) {
    delete tensor;
  }
  tensors->clear();
}
}  // namespace

std::shared_ptr<kernel::BaseKernel> AscendGEDelegate::CreateKernel(const std::shared_ptr<AnfNode> &node) {
  // step I - Convert to cnode
  if (!utils::isa<CNodePtr>(node)) {
    MS_LOG(ERROR) << "AscendGEDelegate Input node not a cnode.";
    return nullptr;
  }
  auto cnode = utils::cast<CNodePtr>(node);
  if (cnode == nullptr) {
    MS_LOG(ERROR) << "Cast to cnode return nullptr.";
    return nullptr;
  }
  auto base_operator = FuncGraphUtils::GetCNodeOperator(cnode);
  if (base_operator == nullptr) {
    MS_LOG(ERROR) << "Get base_operator return nullptr.";
    return nullptr;
  }
  std::vector<InferTensor *> inputs;
  inputs.reserve(cnode->size());
  for (size_t i = 1; i < cnode->size(); i++) {
    auto cnode_input = cnode->input(i);
    if (!utils::isa<ParameterPtr>(cnode_input)) {
      MS_LOG(ERROR) << "Create inputs of kernel failed.";
      FreeTensors(&inputs);
      return nullptr;
    }
    auto input = lite::TensorAdapter::Convert2Tensor(cnode->input(i));
    if (input == nullptr) {
      MS_LOG(ERROR) << "Create inputs of kernel failed.";
      FreeTensors(&inputs);
      return nullptr;
    }
    inputs.emplace_back(input);
  }
  if (inputs.size() != cnode->size()) {
    MS_LOG(ERROR) << "Create inputs of kernel failed.";
    FreeTensors(&inputs);
    return nullptr;
  }
  auto outputs = lite::TensorAdapter::Convert2Tensors(cnode);
  kernel::InferPrimitive prim({base_operator, cnode});
  return std::make_shared<kernel::AscendGESubgraphKernel>(inputs, outputs, prim, ctx_, config_infos_);
}

ExtendDelegate *AscendDelegateCreator(const std::shared_ptr<Context> &ctx, const ConfigInfos &config_infos) {
  return new AscendGEDelegate(ctx, config_infos);
}

REG_DELEGATE(kAscend, kAscendGEProvider, AscendDelegateCreator);
}  // namespace mindspore
