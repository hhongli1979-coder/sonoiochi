/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include "common/graph_kernel/core/graph_kernel_expander.h"

#include <string>
#include <utility>
#include <vector>
#include <algorithm>

#include "ir/graph_utils.h"
#include "utils/anf_utils.h"
#include "utils/ms_context.h"
#include "common/graph_kernel/graph_kernel_flags.h"
#include "common/graph_kernel/core/graph_builder.h"
#include "common/graph_kernel/core/graph_kernel_callback.h"
#include "common/graph_kernel/core/graph_kernel_utils.h"
#include "common/graph_kernel/adapter/callback_impl.h"
#include "common/graph_kernel/adapter/graph_kernel_expander_with_py.h"

namespace mindspore::graphkernel {
void DefaultExpander::GetInputsAndOutputs(const CNodePtr &node, expanders::BaseInfoList &inputs,
                                          expanders::BaseInfoList &outputs) {
  auto cb = Callback::Instance();
  MS_EXCEPTION_IF_NULL(cb);
  for (size_t i = 0; i < inputs.size(); i++) {
    inputs[i].shape = cb->GetInputShape(node, i);
    inputs[i].type = cb->GetInputType(node, i);
    inputs[i].format = cb->GetInputFormat(node, i);
  }
  for (size_t i = 0; i < outputs.size(); i++) {
    outputs[i].shape = cb->GetOutputShape(node, i);
    outputs[i].type = cb->GetOutputType(node, i);
    outputs[i].format = cb->GetOutputFormat(node, i);
  }
}

std::string DefaultExpander::GetProcess(const CNodePtr &node) {
  auto cb = Callback::Instance();
  MS_EXCEPTION_IF_NULL(cb);
  return cb->GetProcessor(node);
}

FuncGraphPtr DefaultExpander::CreateExpandFuncGraph(const CNodePtr &node) {
  auto expander_ptr = expanders::OpExpanderFactory::Instance().GetExpander(AnfUtils::GetCNodeName(node));
  if (expander_ptr == nullptr) {
    MS_LOG(INFO) << "expander not found " << node->fullname_with_scope();
    return nullptr;
  }
  expanders::BaseInfoList inputs(node->size() - 1);
  expanders::BaseInfoList outputs(AnfUtils::GetOutputTensorNum(node));
  GetInputsAndOutputs(node, inputs, outputs);
  auto &attrs = GetCNodePrimitive(node)->attrs();
  auto litegraph = expander_ptr->Run(inputs, outputs, attrs, GetProcess(node));
  if (litegraph == nullptr) {
    MS_LOG(INFO) << "undo expanding " << node->fullname_with_scope();
    return nullptr;
  }
  return GkUtils::LiteGraph2AnfGraph(litegraph);
}

AnfNodePtr GraphKernelExpander::CreateExpandGraphKernel(const FuncGraphPtr &new_func_graph, const CNodePtr &old_node) {
  auto func_graph = old_node->func_graph();
  std::vector<AnfNodePtr> inputs(old_node->inputs().begin() + 1, old_node->inputs().end());
  auto graph_kernel_node = CreateNewFuseCNode(func_graph, new_func_graph, inputs);
  MS_LOG(DEBUG) << "Expand node: " << old_node->fullname_with_scope()
                << " with: " << graph_kernel_node->fullname_with_scope();
  return graph_kernel_node;
}

AnfNodePtr DefaultExpander::Run(const AnfNodePtr &node) {
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto new_func_graph = CreateExpandFuncGraph(cnode);
  if (new_func_graph == nullptr) {
    return nullptr;
  }
  return NewValueNode(new_func_graph);
}

ExpanderPtr GraphKernelExpander::GetExpander(const AnfNodePtr &) { return std::make_shared<DefaultExpander>(); }

bool GraphKernelExpander::DoExpand(const FuncGraphPtr &func_graph) {
  bool changed = false;
  auto todos = TopoSort(func_graph->get_return());
  std::reverse(todos.begin(), todos.end());
  auto mng = func_graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  for (const auto &n : todos) {
    auto node = n->cast<CNodePtr>();
    if (node == nullptr || AnfUtils::IsGraphKernel(node) || GkUtils::IsKeepBasicNode(node) ||
        !AnfUtils::IsRealKernel(node) || !CanExpand(node)) {
      continue;
    }

    MS_LOG(DEBUG) << "Expanding node: " << node->fullname_with_scope();
    auto new_node = GetExpander(node)->Run(node);
    if (new_node == nullptr) {
      MS_LOG(DEBUG) << "Skipped node: " << node->fullname_with_scope();
      continue;
    }
    auto expand_fg = GetValueNode<FuncGraphPtr>(new_node);
    auto cnode = node->cast<CNodePtr>();
    expand_fg->set_attr(FUNC_GRAPH_ATTR_GRAPH_KERNEL, MakeValue(AnfUtils::GetCNodeName(cnode)));
    auto graph_kernel_node = CreateExpandGraphKernel(expand_fg, cnode);
    if (graph_kernel_node == nullptr) {
      MS_LOG(DEBUG) << "Skipped node: " << node->fullname_with_scope();
      continue;
    }
    if (AnfUtils::GetOutputTensorNum(node) != AnfUtils::GetOutputTensorNum(graph_kernel_node)) {
      MS_LOG(ERROR) << "The output num of composite node (" << AnfUtils::GetOutputTensorNum(graph_kernel_node)
                    << ") does not match the original basic node (" << AnfUtils::GetOutputTensorNum(node) << ")."
                    << node->fullname_with_scope();
      continue;
    }
    (void)mng->Replace(node, graph_kernel_node);
    changed = true;
  }
  return changed;
}

bool GraphKernelExpander::Run(const FuncGraphPtr &func_graph) {
  expand_ops_ = InitOpList();
  return DoExpand(func_graph);
}

ExpanderPtr GetExpander(bool abstract) {
  if (abstract) {
    CallbackImplRegister g_graphkernel_callback([]() { return static_cast<Callback *>(new CallbackImpl2()); });
  }
  return std::make_shared<DefaultExpander>();
}

AnfNodePtr ExpandCNode(const AnfNodePtr &node, bool abstract, bool python) {
  if (std::getenv("testpy")) python = true;
  auto expander = python ? GetPyExpander(abstract) : GetExpander(abstract);
  return expander->Run(node);
}
}  // namespace mindspore::graphkernel
