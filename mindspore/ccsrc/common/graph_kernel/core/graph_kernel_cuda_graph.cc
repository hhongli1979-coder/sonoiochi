/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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
#include "common/graph_kernel/core/graph_kernel_cuda_graph.h"

#include <algorithm>
#include <unordered_map>
#include <set>
#include <utility>
#include <fstream>
#include <string>

#include "utils/hash_map.h"
#include "mindspore/core/ops/core_ops.h"
#include "mindspore/core/ir/func_graph_cloner.h"
#include "ir/graph_utils.h"
#include "utils/anf_utils.h"
#include "utils/ms_context.h"
#include "utils/file_utils.h"
#include "kernel/common_utils.h"
#include "common/graph_kernel/core/graph_kernel_callback.h"
#include "common/graph_kernel/core/graph_kernel_utils.h"
#include "common/graph_kernel/core/graph_builder.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore::graphkernel {
const char CUDAGRAPH[] = "cudagraph";
const size_t TWO = 2;
void AddDependNode(const FuncGraphPtr &func_graph, const AnfNodePtr &data_node,
                   const std::vector<AnfNodePtr> &input_list, const AnfNodePtr &user_node, int index) {
  AnfNodePtrList d_inputs = {NewValueNode(prim::kPrimDepend), data_node};
  std::copy_if(input_list.cbegin(), input_list.cend(), std::back_inserter(d_inputs),
               [](const AnfNodePtr &input) { return (input != data_node); });
  if (d_inputs.size() == TWO) {
    return;
  }
  auto depend_cnode = func_graph->NewCNode(d_inputs);
  depend_cnode->set_abstract(data_node->abstract());
  func_graph->AddNode(depend_cnode);
  auto user_cnode = user_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(user_cnode);
  user_cnode->set_input(IntToSize(index), depend_cnode);
}

void GraphKernelCudaGraph::Init(const FuncGraphPtr &func_graph) {
  nodes_ = TopoSort(func_graph->get_return(), SuccIncoming,
                    [](const AnfNodePtr &node) { return node->isa<CNode>() ? FOLLOW : EXCLUDE; });
  std::vector<AnfNodePtr> temporary_node;
  for (size_t i = 0; i <= nodes_.size(); i++) {
    if (i == nodes_.size() || !common::AnfAlgo::IsGraphKernel(nodes_[i])) {
      if (temporary_node.size() > 0) {
        kernel_list_.emplace_back(temporary_node);
        kernel_list_end_.emplace_back(i);
      }
      temporary_node.clear();
    } else {
      temporary_node.emplace_back(nodes_[i]);
    }
  }
  for (auto &node : nodes_) {
    auto inputs = node->cast<CNodePtr>()->inputs();
    for (auto &input : inputs) {
      if (input->isa<CNode>()) {
        input_cnode_[node]++;
        output_cnode_[input]++;
      }
    }
  }
}

void GraphKernelCudaGraph::GetNodeListInputOuput(const std::vector<AnfNodePtr> &nodes, std::vector<AnfNodePtr> *inputs,
                                                 std::vector<AnfNodePtr> *outputs) {
  std::map<AnfNodePtr, int> in_d;
  std::map<AnfNodePtr, int> out_d;
  for (auto &node : nodes) {
    in_d[node] = 0;
    out_d[node] = 0;
  }
  for (auto &node : nodes) {
    auto inputs = node->cast<CNodePtr>()->inputs();
    for (auto &input : inputs) {
      if (out_d.find(input) != out_d.end()) {
        out_d[input]++;
        in_d[node]++;
      }
    }
  }
  for (auto &node : nodes) {
    if (in_d[node] < input_cnode_[node]) {
      inputs->emplace_back(node);
    }
    if (out_d[node] < output_cnode_[node]) {
      outputs->emplace_back(node);
    }
  }
}

void GraphKernelCudaGraph::SetCudaGraphKernelMod(const std::vector<AnfNodePtr> &kernel_nodes) {
  kernel_builder_->AkgSetCudaGraphKernelMod(kernel_nodes);
}

void AddDependGraphToCommonNode(const FuncGraphPtr &func_graph, const AnfNodePtrList &sub_nodes,
                                const AnfNodePtrList &output_list, const AnfNodePtr &user_node) {
  if (sub_nodes.size() <= 1) {
    return;
  }
  std::set<AnfNodePtr> node_set;
  for (auto &node : sub_nodes) {
    node_set.insert(node);
  }
  auto cnode = user_node->cast<CNodePtr>();
  auto inputs = cnode->inputs();
  for (size_t i = 1; i < inputs.size(); i++) {
    if (node_set.find(inputs[i]) != node_set.end()) {
      AddDependNode(func_graph, inputs[i], output_list, user_node, i);
      break;
    }
  }
}

void AddDependGraphToGraphNode(const FuncGraphPtr &func_graph, const AnfNodePtrList &sub_nodes,
                               const AnfNodePtrList &output_list, const AnfNodePtrList &user_nodes) {
  if (sub_nodes.size() <= 1) {
    return;
  }
  for (auto &user_node : user_nodes) {
    AddDependGraphToCommonNode(func_graph, sub_nodes, output_list, user_node);
  }
}

bool GraphKernelCudaGraph::Run(const FuncGraphPtr &func_graph) {
  auto mng = func_graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  bool changed = true;
  Init(func_graph);
  for (auto &kernel_nodes : kernel_list_) {
    SetCudaGraphKernelMod(kernel_nodes);
    AnfNodePtrList inputs;
    AnfNodePtrList outputs;
    GetNodeListInputOuput(kernel_nodes, &inputs, &outputs);
    sub_graph_list.emplace_back(std::make_shared<SubGraph>(kernel_nodes, inputs, outputs));
  }
  for (size_t i = 0; i < sub_graph_list.size(); i++) {
    for (size_t j = i + 1; j < sub_graph_list.size(); j++) {
      AddDependGraphToGraphNode(func_graph, sub_graph_list[i]->nodes_, sub_graph_list[i]->outputs_,
                                sub_graph_list[j]->inputs_);
    }
    for (size_t j = kernel_list_end_[i]; j < nodes_.size(); j++) {
      if (!common::AnfAlgo::IsGraphKernel(nodes_[j])) {
        AddDependGraphToCommonNode(func_graph, sub_graph_list[i]->nodes_, sub_graph_list[i]->outputs_, nodes_[j]);
      }
    }
  }

  mng->RemoveRoots();
  mng->KeepRoots({func_graph});
  return changed;
}
}  // namespace mindspore::graphkernel
