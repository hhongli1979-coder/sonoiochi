/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "backend/optimizer/trt_pass/graph_partition.h"

#include <memory>
#include <vector>
#include <set>
#include <map>
#include <algorithm>
#include <utility>
#include <string>
#include "utils/ms_context.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "backend/optimizer/trt_pass/trt_op_factory.h"
#include "vm/segment_runner.h"
#include "debug/anf_ir_dump.h"

namespace mindspore {
namespace opt {
namespace {
bool WeightCheck(const AnfNodePtr &node) {
  static std::map<std::string, std::set<size_t>> weight_list = {
    {kConv2DOpName, {1}}, {kBatchNorm, {1, 2, 3, 4}}, {kConv2DBackpropInputOpName, {1}}, {kBiasAddOpName, {1}}};

  MS_EXCEPTION_IF_NULL(node);
  const std::string &op_name = AnfAlgo::GetCNodePrimitive(node)->name();
  auto iter = weight_list.find(op_name);
  if (iter != weight_list.end()) {
    std::vector<session::KernelWithIndex> real_inputs;
    AnfAlgo::GetRealInputs(node, &real_inputs);

    for (auto index : iter->second) {
      if (index >= real_inputs.size()) {
        MS_LOG(EXCEPTION) << "index out of range. node: " << node->DebugString() << ", index: " << index
                          << real_inputs.size();
      }

      if (real_inputs[index].first->isa<Parameter>() &&
          !AnfAlgo::IsParameterWeight(real_inputs[index].first->cast<ParameterPtr>())) {
        return false;
      }
    }

    return true;
  }
  return true;
}

std::unordered_map<AnfNodePtr, NodeInfo> NodeAnnotation(const FuncGraphPtr &func_graph) {
  std::unordered_map<AnfNodePtr, NodeInfo> res;

  const std::vector<AnfNodePtr> &node_list = TopoSort(func_graph->get_return());
  for (size_t i = 0; i < node_list.size(); i++) {
    const auto &node = node_list[i];
    if (!node->isa<CNode>()) {
      continue;
    }

    if (!AnfAlgo::IsRealKernel(node)) {
      res[node] = NodeInfo(NodeType::kSupport, i);
      continue;
    }

    const std::string &op_name = AnfAlgo::GetCNodePrimitive(node)->name();
    const auto &converter_factory = TrtOpFactory::GetInstance();
    ConvertFunc convert_func = converter_factory.GetConvertFunc(op_name);
    if (!convert_func) {
      res[node] = NodeInfo(NodeType::kUnSupport, i);
    }

    // Trt requires certain input to be weight.
    res[node] = WeightCheck(node) ? NodeInfo(NodeType::kSupport, i) : NodeInfo(NodeType::kUnSupport, i);
  }

  return res;
}
}  // namespace

void GraphPartition::NewSubGraph(NodeInfo *node_info) {
  static size_t trt_id = 0;
  static size_t native_id = 0;

  node_info->graph_id_ = node_info->type() == NodeType::kSupport ? std::string("Trt_") + std::to_string(trt_id++)
                                                                 : std::string("Native_") + std::to_string(native_id++);
}

bool GraphPartition::ExistCycleAfterMerge(const AnfNodePtr &node, const std::string &target_graph_id) {
  MS_EXCEPTION_IF_NULL(node);

  size_t input_num = AnfAlgo::GetInputTensorNum(node);
  for (size_t input_index = 0; input_index < input_num; ++input_index) {
    auto input_node = AnfAlgo::GetInputNode(node->cast<CNodePtr>(), input_index);
    if (input_node == nullptr || input_node->isa<ValueNode>() || input_node->isa<Parameter>()) continue;

    if (node_annotation_[input_node].graph_id() == target_graph_id) {
      continue;
    }

    if (dependency_.ExistDenpendency(node_annotation_[input_node].graph_id(), target_graph_id)) {
      return true;
    }
  }
  return false;
}

void GraphPartition::MergeParentBranchRecursively(const AnfNodePtr &node, const std::string &old_graph_id,
                                                  const std::string &new_graph_id) {
  node_annotation_[node].graph_id_ = new_graph_id;

  size_t input_num = AnfAlgo::GetInputTensorNum(node);
  for (size_t input_index = 0; input_index < input_num; ++input_index) {
    auto input_node = AnfAlgo::GetInputNode(node->cast<CNodePtr>(), input_index);
    if (input_node == nullptr || input_node->isa<ValueNode>() || input_node->isa<Parameter>()) continue;

    if (node_annotation_[input_node].graph_id() == old_graph_id) {
      MergeParentBranchRecursively(input_node, old_graph_id, new_graph_id);
    }
  }

  dependency_.InheritDenpendency(new_graph_id, old_graph_id);
}

bool GraphPartition::ClassifyNodes(const FuncGraphPtr &func_graph) {
  const std::vector<AnfNodePtr> &node_list = TopoSort(func_graph->get_return());
  for (const auto &item : node_list) {
    const auto &node = item->cast<CNodePtr>();
    if (node == nullptr) continue;

    // Alloc new subgraph temporarily. May be merged to other parent subgraph latter.
    NodeInfo &current_node_info = node_annotation_[node];
    NewSubGraph(&current_node_info);

    size_t input_num = AnfAlgo::GetInputTensorNum(node);
    for (size_t input_index = 0; input_index < input_num; ++input_index) {
      auto input_node = AnfAlgo::GetInputNode(node->cast<CNodePtr>(), input_index);
      if (input_node == nullptr || input_node->isa<ValueNode>() || input_node->isa<Parameter>()) continue;

      const NodeInfo &parent_node_info = node_annotation_[input_node];
      if (current_node_info.type() != parent_node_info.type()) {
        dependency_.AddDenpendency(current_node_info.graph_id(), parent_node_info.graph_id());
        continue;
      }

      // Current and parent with same node type.
      // Try to merge current node to parent subgraph.
      if (ExistCycleAfterMerge(input_node, parent_node_info.graph_id())) {
        dependency_.InheritDenpendency(current_node_info.graph_id(), parent_node_info.graph_id());
      } else {
        // Merge current node to parent subgraph
        if (current_node_info.final() == false) {
          current_node_info.graph_id_ = parent_node_info.graph_id_;
        } else {
          // Merge branch 2 to branch 1 if banch 1, branch 2 and current node type are same.
          //   b1   b2      b1   b1
          //    \   /  -->   \   /
          //      n            n
          MergeParentBranchRecursively(input_node, parent_node_info.graph_id(), current_node_info.graph_id());
        }

        current_node_info.final_ = true;
      }
    }
  }
  return true;
}

std::map<const std::string, AnfNodePtrList> GraphPartition::SegmentGraph() {
  std::map<const std::string, AnfNodePtrList> segments;
  for (const auto &item : node_annotation_) {
    const std::string &graph_id = item.second.graph_id();
    if (graph_id.find("Trt") != std::string::npos && AnfAlgo::GetCNodePrimitive(item.first)->name() != kReturnOpName) {
      segments[graph_id].push_back(item.first);
    }
  }

  for (auto &segment : segments) {
    std::sort(segment.second.begin(), segment.second.end(),
              [this](const AnfNodePtr &node1, const AnfNodePtr &node2) {
                size_t index1 = this->node_annotation_[node1].topo_index();
                size_t index2 = this->node_annotation_[node2].topo_index();
                return index1 < index2;
              });
  }

  return segments;
}

bool GraphPartition::Run(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  // 1. node annotation
  node_annotation_ = NodeAnnotation(func_graph);

  // 2.1 adjacency spread
  ClassifyNodes(func_graph);

  // 2.2
  const auto &graphs_partition = SegmentGraph();
  for (const auto &item : graphs_partition) {
    FuncGraphPtr fg;
    AnfNodePtrList inputs;
    AnfNodePtrList outputs;
    // The node list should keep topo sort.
    std::tie(fg, inputs, outputs) = compile::TransformSegmentToAnfGraph(item.second);
    DumpIR("Trt_partition", fg);
    FuncGraphManagerPtr mng = fg->manager();
    if (mng == nullptr) {
      mng = Manage(fg, false);
      fg->set_manager(mng);
    }

    auto func_node = NewValueNode(fg);
    std::vector<AnfNodePtr> fn_inputs;
    fn_inputs.push_back(func_node);
    fn_inputs.insert(fn_inputs.end(), inputs.begin(), inputs.end());
    auto fuse_node = func_graph->NewCNode(fn_inputs);
    // TODO: set input and parameter abstract.
    // TODO: set kernel info
    // Replace fused node
    func_graph->manager()->Replace(outputs[0], fuse_node);
  }
  // 4. convert subgraph to trt layer

  return true;
}
}  // namespace opt
}  // namespace mindspore