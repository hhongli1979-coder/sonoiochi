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
#include "pre_activate/ascend/format_type/refresh_node_device_info.h"

#include <vector>
#include <memory>
#include <utility>
#include <map>
#include <string>

#include "session/anf_runtime_algorithm.h"
#include "device/ascend/back_kernel_selecter.h"
namespace mindspore {
namespace opt {
using NodeWithIndex = std::pair<AnfNodePtr, size_t>;
namespace {
using KernelBuilder = kernel::KernelBuildInfo::KernelBuildInfoBuilder;
bool MergeCastAndParameter(const FuncGraphPtr &graph, const CNodePtr &node,
                           const std::map<AnfNodePtr, std::vector<NodeWithIndex>> &used_map) {
  MS_EXCEPTION_IF_NULL(node);
  if (AnfAlgo::GetCNodeName(node) != prim::kPrimCast->name()) {
    return false;
  }
  auto input_node = AnfAlgo::GetInputNode(node, 0);
  if (input_node->isa<CNode>()) {
    return false;
  }
  if (used_map.find(input_node) == used_map.end()) {
    MS_LOG(EXCEPTION) << "Cannot find the node [" << input_node->DebugString()
                      << "] in the graph manager's node used map!";
  }
  auto para_users = used_map.find(input_node)->second;
  if (para_users.size() > 1) {
    return false;
  }
  auto kernel_builder = std::make_shared<KernelBuilder>(AnfAlgo::GetSelectKernelBuildInfo(input_node));
  kernel_builder->SetOutputsDeviceType({AnfAlgo::GetOutputInferDataType(node, 0)});
  AnfAlgo::SetSelectKernelBuildInfo(kernel_builder->Build(), input_node.get());
  if (used_map.find(node) == used_map.end()) {
    MS_LOG(EXCEPTION) << "Cannot find the node [" << node->DebugString() << "] in the graph manager's node used map!";
  }
  auto cast_users = used_map.find(node)->second;
  for (const auto &node_with_idx : cast_users) {
    MS_EXCEPTION_IF_NULL(node_with_idx.first);
    auto cnode = node_with_idx.first->cast<CNodePtr>();
    AnfAlgo::SetNodeInput(cnode, input_node, node_with_idx.second);
  }
  return true;
}

void RefreshFormatInfo(const FuncGraphPtr &graph, const AnfNodePtr &node,
                       const std::map<AnfNodePtr, std::vector<NodeWithIndex>> &used_map) {
  MS_EXCEPTION_IF_NULL(node);
  if (node->isa<CNode>()) {
    MS_LOG(WARNING) << "Cannot using the node [ " << node->DebugString() << "to refresh this format!";
    return;
  }

  std::string changed_format = kOpFormat_DEFAULT;
  if (used_map.find(node) == used_map.end()) {
    MS_LOG(EXCEPTION) << "Cannot find the node [" << node->DebugString() << "] in the graph manager's node used map!";
  }
  auto users = used_map.find(node)->second;
  auto kernel_builder = std::make_shared<KernelBuilder>(AnfAlgo::GetSelectKernelBuildInfo(node));
  if (users.size() == 1) {
    if (!AnfAlgo::IsRealKernel(users.begin()->first)) {
      return;
    }
    changed_format = AnfAlgo::GetInputFormat(users.begin()->first, users.begin()->second);
  } else {
    size_t need_trans_format_count = 0;
    size_t default_format_count = 0;
    bool format_inited = false;
    for (const auto &next_node_with_index : users) {
      if (!AnfAlgo::IsRealKernel(next_node_with_index.first)) {
        continue;
      }
      auto input_format = AnfAlgo::GetInputFormat(next_node_with_index.first, next_node_with_index.second);
      // changed_format has not inited before
      if (!format_inited && kHWSpecialFormatSet.find(input_format) != kHWSpecialFormatSet.end()) {
        changed_format = input_format;
        format_inited = true;
      }
      // changed_format has inited & the output node's input format is equal with the changed_format
      if (kHWSpecialFormatSet.find(input_format) != kHWSpecialFormatSet.end() && changed_format == input_format) {
        ++need_trans_format_count;
      } else if (kHWSpecialFormatSet.find(input_format) != kHWSpecialFormatSet.end() &&
                 changed_format != input_format) {
        // if the changed_format has been init by a special format and this node connected with other special format
        // the parameter or valuenode's output format should be change to the default otherwise the output should insert
        // two transdata like this :
        // A(special format1) ->transdata(default)->transdata(sepcial format2)->B(special format2))
        changed_format = kOpFormat_DEFAULT;
      }
      if (input_format == kOpFormat_DEFAULT) {
        default_format_count++;
      }
    }
    if (changed_format != kOpFormat_DEFAULT) {
      changed_format = need_trans_format_count > default_format_count ? changed_format : kOpFormat_DEFAULT;
    }
  }
  kernel_builder->SetOutputsFormat({changed_format});
  AnfAlgo::SetSelectKernelBuildInfo(kernel_builder->Build(), node.get());
}
}  // namespace
bool RefreshNodeDeviceInfo::Run(const mindspore::FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  bool change = false;
  std::vector<AnfNodePtr> node_list = TopoSort(graph->get_return());
  std::vector<AnfNodePtr> parameter_valuenode_list;
  std::list<CNodePtr> weight_cnode_list;
  std::map<AnfNodePtr, std::vector<NodeWithIndex>> nodes_relation_map;
  std::vector<CNodePtr> cast_node_list;
  for (const auto &node : node_list) {
    if (AnfAlgo::IsReusedNode(node)) {
      continue;
    }
    MS_EXCEPTION_IF_NULL(node);
    if (node->isa<CNode>()) {
      auto cnode = node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(cnode);
      // Construct the node relation map
      for (size_t index = 0; index < AnfAlgo::GetInputTensorNum(cnode); ++index) {
        auto input_node = AnfAlgo::GetInputNode(cnode, index);
        NodeWithIndex node_with_index = {cnode, index};
        if (nodes_relation_map.find(input_node) != nodes_relation_map.end()) {
          nodes_relation_map[input_node].emplace_back(node_with_index);
        } else {
          nodes_relation_map[input_node] = {node_with_index};
        }
      }
      if (AnfAlgo::IsRealKernel(cnode) && !AnfAlgo::IsFeatureMapOutput(cnode)) {
        weight_cnode_list.push_front(cnode);
      }
      if (AnfAlgo::GetCNodeName(cnode) == prim::kPrimCast->name()) {
        cast_node_list.push_back(cnode);
      }
    }
    if (node->isa<Parameter>() && IsValueNode<tensor::Tensor>(node)) {
      parameter_valuenode_list.push_back(node);
    }
  }

  for (const auto &node : weight_cnode_list) {
    if (kernel_selecter_ == nullptr) {
      kernel_selecter_ = std::make_shared<device::ascend::BackKernelSelecter>(graph);
    }
    kernel_selecter_->SelectKernelInfo(node);
  }

  for (const auto &cnode : cast_node_list) {
    MergeCastAndParameter(graph, cnode, nodes_relation_map);
  }

  for (const auto &node : parameter_valuenode_list) {
    RefreshFormatInfo(graph, node, nodes_relation_map);
  }
  return change;
}
}  // namespace opt
}  // namespace mindspore
