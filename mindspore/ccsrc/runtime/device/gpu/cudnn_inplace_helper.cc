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
#include "runtime/device/gpu/cudnn_inplace_helper.h"

namespace mindspore {
namespace device {
namespace gpu {
void CudnnInplaceHelper::BuildCudnnInplaceGroupInfo(const session::KernelGraph *graph) {
  if (is_alloc_inplace_res_[graph->graph_id()]) {
    return;
  }
  is_alloc_inplace_res_[graph->graph_id()] = true;

  auto kernel_cnodes = graph->execution_order();
  for (auto &kernel : kernel_cnodes) {
    MS_EXCEPTION_IF_NULL(kernel);
    // group id
    auto primitive = AnfAlgo::GetCNodePrimitive(kernel);
    if (primitive == nullptr) {
      continue;
    }
    auto inplace_group_attr = primitive->GetAttr("inplace_group");
    if (inplace_group_attr != nullptr) {
      auto group_id = GetValue<uint32_t>(inplace_group_attr);

      auto algo_attr = primitive->GetAttr("inplace_algo");
      MS_EXCEPTION_IF_NULL(algo_attr);
      auto algo = GetValue<std::string>(algo_attr);

      auto output_index_attr = primitive->GetAttr("inplace_output_index");
      MS_EXCEPTION_IF_NULL(output_index_attr);
      auto output_index = GetValue<uint32_t>(output_index_attr);
      cudnn_inplace_node_info_[kernel]["inplace"].group_id_ = group_id;
      cudnn_inplace_node_info_[kernel]["inplace"].algo_ = algo;
      cudnn_inplace_node_info_[kernel]["inplace"].inplace_output_index_ = output_index;

      cudnn_inplace_group_info_[group_id][algo] = kernel;
    }

    auto skip_group_attr = primitive->GetAttr("skip_group");
    if (skip_group_attr != nullptr) {
      auto group_id = GetValue<uint32_t>(skip_group_attr);
      cudnn_inplace_node_info_[kernel]["skip"].group_id_ = group_id;
    }

    auto aggregate_group_attr = primitive->GetAttr("aggregate_group");
    if (aggregate_group_attr != nullptr) {
      auto group_id = GetValue<uint32_t>(aggregate_group_attr);

      auto input_index_attr = primitive->GetAttr("aggregate_input_index");
      MS_EXCEPTION_IF_NULL(input_index_attr);
      auto input_index = GetValue<uint32_t>(input_index_attr);

      cudnn_inplace_node_info_[kernel]["aggregate"].group_id_ = group_id;
      cudnn_inplace_node_info_[kernel]["aggregate"].aggregate_inplace_index_ = input_index;
    }
  }
}

bool CudnnInplaceHelper::IsInplaceNode(const AnfNodePtr &node, const std::string &type) {
  auto iter1 = cudnn_inplace_node_info_.find(node);
  if (iter1 == cudnn_inplace_node_info_.end()) {
    return false;
  }
  auto iter2 = iter1->second.find(type);
  if (iter2 == iter1->second.end()) {
    return false;
  }
  return true;
}

uint32_t CudnnInplaceHelper::GroupId(const AnfNodePtr &node, const std::string &type) {
  auto iter1 = cudnn_inplace_node_info_.find(node);
  if (iter1 == cudnn_inplace_node_info_.end()) {
    MS_LOG(EXCEPTION) << "[inplace optimizer]: " << node->fullname_with_scope() << " is not inplace node.";
  }

  auto iter2 = iter1->second.find(type);
  if (iter2 == iter1->second.end()) {
    MS_LOG(EXCEPTION) << "[inplace optimizer]: " << node->fullname_with_scope() << " is not inplace node.";
  }

  return iter2->second.group_id_;
}

std::string CudnnInplaceHelper::Algo(const AnfNodePtr &node) {
  auto iter = cudnn_inplace_node_info_.find(node);
  if (iter == cudnn_inplace_node_info_.end() || iter->second.find("inplace") == iter->second.end()) {
    MS_LOG(EXCEPTION) << "[inplace optimizer]: " << node->fullname_with_scope() << " is not inplace node.";
  }
  return iter->second.find("inplace")->second.algo_;
}

AnfNodePtr CudnnInplaceHelper::Node(const uint32_t &group_id, const std::string &algo) {
  auto iter1 = cudnn_inplace_group_info_.find(group_id);
  if (iter1 == cudnn_inplace_group_info_.end()) {
    MS_LOG(EXCEPTION) << "[inplace optimizer]: node not exist, group_id: " << group_id << ", algo: " << algo;
  }

  auto iter2 = iter1->second.find(algo);
  if (iter2 == iter1->second.end()) {
    MS_LOG(EXCEPTION) << "[inplace optimizer]: node not exist, group_id: " << group_id << ", algo: " << algo;
  }
  return iter2->second;
}

uint32_t CudnnInplaceHelper::InplaceOutputIndex(const AnfNodePtr &node) {
  auto iter = cudnn_inplace_node_info_.find(node);
  if (iter == cudnn_inplace_node_info_.end() || iter->second.find("inplace") == iter->second.end()) {
    MS_LOG(EXCEPTION) << "[inplace optimizer]: " << node->fullname_with_scope() << " is not inplace node.";
  }
  return iter->second.find("inplace")->second.inplace_output_index_;
}

uint32_t CudnnInplaceHelper::AggregateInputIndex(const AnfNodePtr &node) {
  auto iter = cudnn_inplace_node_info_.find(node);
  if (iter == cudnn_inplace_node_info_.end() || iter->second.find("aggregate") == iter->second.end()) {
    MS_LOG(EXCEPTION) << "[inplace optimizer]: " << node->fullname_with_scope() << " is not inplace node.";
  }
  return iter->second.find("aggregate")->second.aggregate_inplace_index_;
}
}  // namespace gpu
}  // namespace device
}  // namespace mindspore
