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

#include "mindspore/ccsrc/plugin/device/ascend/optimizer/ffts/ffts_utils.h"
#include <string>
#include <vector>
#include <utility>
#include <nlohmann/json.hpp>
#include "include/common/utils/utils.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/session/anf_runtime_algorithm.h"

namespace mindspore {
namespace opt {
void from_json(const nlohmann::json &json, OpCut &value) {
  json.at("split_cut_index").get_to(value.split_cut_index);
  json.at("reduce_cut_index").get_to(value.reduce_cut_index);
  json.at("cut_id").get_to(value.cut_id);
}

void to_json(nlohmann::json &json, const OpCut &value) {
  json = nlohmann::json{
    {"split_cut_index", value.split_cut_index}, {"reduce_cut_index", value.reduce_cut_index}, {"cut_id", value.cut_id}};
}

void from_json(const nlohmann::json &json, ThreadSliceInfo &value) {
  json.at("thread_mode").get_to(value.thread_mode);
  json.at("thread_scope_id").get_to(value.thread_scope_id);
  // json.at("node_num_in_scope").get_to(value.node_num_in_scope);
  json.at("is_input_node_in_scope").get_to(value.is_input_node_in_scope);
  json.at("is_output_node_in_scope").get_to(value.is_output_node_in_scope);
  json.at("is_first_node").get_to(value.is_first_node);
  json.at("is_last_node").get_to(value.is_last_node);
  json.at("orig_node").get_to(value.orig_node);
  json.at("slice_num").get_to(value.slice_num);
  json.at("window_size").get_to(value.window_size);
  json.at("slice_id").get_to(value.slice_id);
  json.at("cut_type").get_to(value.cut_type);
  json.at("orig_input_shape").get_to(value.orig_input_shape);
  json.at("orig_output_shape").get_to(value.orig_output_shape);
  json.at("input_tensor_slices").get_to(value.input_tensor_slices);
  json.at("output_tensor_slices").get_to(value.output_tensor_slices);
  json.at("dependencies").get_to(value.dependencies);
}

void to_json(nlohmann::json &json, const ThreadSliceInfo &value) {
  json = nlohmann::json{{"thread_mode", value.thread_mode},
                        {"thread_scope_id", value.thread_scope_id},
                        // {"node_num_in_scope", value.node_num_in_scope},
                        {"is_input_node_in_scope", value.is_input_node_in_scope},
                        {"is_output_node_in_scope", value.is_output_node_in_scope},
                        {"is_first_node", value.is_first_node},
                        {"is_last_node", value.is_last_node},
                        {"orig_node", value.orig_node},
                        {"slice_num", value.slice_num},
                        {"window_size", value.window_size},
                        {"slice_id", value.slice_id},
                        {"cut_type", value.cut_type},
                        {"orig_input_shape", value.orig_input_shape},
                        {"orig_output_shape", value.orig_output_shape},
                        {"input_tensor_slices", value.input_tensor_slices},
                        {"output_tensor_slices", value.output_tensor_slices},
                        {"dependencies", value.dependencies}};
}

std::string ThreadSliceInfoDebugString(const ThreadSliceInfo &slice_info) {
  nlohmann::json slice_info_json = slice_info;
  return slice_info_json.dump();
}

void SetThreadSliceInfoToNode(const AnfNodePtr &node, const ThreadSliceInfo &slice_info) {
  nlohmann::json slice_info_json = slice_info;
  common::AnfAlgo::SetNodeAttr(kAttrSgtJsonInfo, MakeValue(slice_info_json.dump()), node);
}

bool GetThreadSliceInfoFromNode(const AnfNodePtr &node, ThreadSliceInfo *slice_info) {
  MS_EXCEPTION_IF_NULL(slice_info);
  if (!node->isa<CNode>() || !common::AnfAlgo::HasNodeAttr(kAttrSgtJsonInfo, node->cast<CNodePtr>())) {
    MS_LOG(INFO) << "Can not get sgt_json_info attr from node[" << node->fullname_with_scope() << "].";
    return false;
  }
  auto slice_info_str = common::AnfAlgo::GetNodeAttr<std::string>(node, kAttrSgtJsonInfo);
  try {
    nlohmann::json slice_info_json = nlohmann::json::parse(slice_info_str);
    slice_info_json.get_to(*slice_info);
  } catch (...) {
    MS_LOG(WARNING) << "Parse sgt json info failed, please check the sgt_json_info attr of node["
                    << node->fullname_with_scope() << "].";
    return false;
  }
  return true;
}

void GetPhonySplitOutputNode(const AnfNodePtr &node, std::vector<KernelWithIndex> *split_node_list) {
  MS_EXCEPTION_IF_NULL(node->func_graph());
  MS_EXCEPTION_IF_NULL(node->func_graph()->manager());
  auto manager = node->func_graph()->manager();
  std::string ori_node_name;
  for (const auto &user : manager->node_users()[node]) {
    if (IsPrimitiveCNode(user.first, prim::kPrimTupleGetItem)) {
      GetPhonySplitOutputNode(user.first, split_node_list);
      continue;
    }
    ThreadSliceInfo thread_slice_info;
    if (GetThreadSliceInfoFromNode(user.first, &thread_slice_info)) {
      auto input_node = user.first->cast<CNodePtr>()->input(user.second);
      auto phony_node = common::AnfAlgo::VisitKernelWithReturnType(input_node, 0);
      if (phony_node.first->isa<CNode>() &&
          IsPrimitiveCNode(phony_node.first->cast<CNodePtr>(), prim::kPrimPhonySplit)) {
        (void)split_node_list->emplace_back(std::make_pair(user.first, phony_node.second));
      }
    }
  }
}

void GetPhonySplitOutputInfo(const AnfNodePtr &node, std::vector<std::tuple<size_t, int64_t, int64_t>> *split_info) {
  std::vector<KernelWithIndex> split_node_list;
  GetPhonySplitOutputNode(node, &split_node_list);
  std::string ori_node_name;
  for (const auto &split_node : split_node_list) {
    ThreadSliceInfo thread_slice_info;
    if (GetThreadSliceInfoFromNode(split_node.first, &thread_slice_info)) {
      if (ori_node_name.empty()) {
        ori_node_name = thread_slice_info.orig_node;
      }
      if (ori_node_name != thread_slice_info.orig_node) {
        MS_LOG(EXCEPTION) << "Error split!";
        return;
      }

      // TODO index is split node's input index, current set N dim.
      size_t index = 0;
      if (thread_slice_info.input_tensor_slices.empty() || index >= thread_slice_info.input_tensor_slices.size()) {
        MS_LOG(EXCEPTION) << "Error thread_slice_info!";
        return;
      }

      // current only support slice batch dim.
      const auto &input_shape = thread_slice_info.input_tensor_slices[index];
      std::vector<int64_t> dim_size;
      (void)std::transform(input_shape.begin(), input_shape.end(), std::back_inserter(dim_size),
                           [](const std::pair<size_t, size_t> &input) {
                             return static_cast<int64_t>(input.second) - static_cast<int64_t>(input.first);
                           });
      int64_t output_size = std::accumulate(dim_size.begin() + 1, dim_size.end(), 1, std::multiplies<int64_t>());
      int64_t offset = output_size * input_shape[0].first;
      output_size = output_size * dim_size[0];
      split_info->emplace_back(std::make_tuple(split_node.second, output_size, offset));
    }
  }
}

void AssignPhonySplitAttr(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  std::vector<std::tuple<size_t, int64_t, int64_t>> split_info;
  GetPhonySplitOutputInfo(node, &split_info);
  std::vector<size_t> index_list;
  std::vector<int64_t> size_list;
  std::vector<int64_t> offset_list;
  for (const auto &info : split_info) {
    index_list.emplace_back(std::get<0>(info));
    size_list.emplace_back(std::get<1>(info));
    offset_list.emplace_back(std::get<2>(info));
  }
  common::AnfAlgo::SetNodeAttr(kAttrSplitInfoIndex, MakeValue(index_list), node);
  common::AnfAlgo::SetNodeAttr(kAttrSplitInfoSize, MakeValue(size_list), node);
  common::AnfAlgo::SetNodeAttr(kAttrSplitInfoOffset, MakeValue(offset_list), node);
}
}  // namespace opt
}  // namespace mindspore