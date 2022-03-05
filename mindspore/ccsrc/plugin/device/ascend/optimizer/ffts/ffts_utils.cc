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
#include "utils/utils.h"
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
  AnfAlgo::SetNodeAttr(kAttrSgtJsonInfo, MakeValue(slice_info_json.dump()), node);
}

bool GetThreadSliceInfoFromNode(const AnfNodePtr &node, ThreadSliceInfo *slice_info) {
  MS_EXCEPTION_IF_NULL(slice_info);
  if (!node->isa<CNode>() || !AnfAlgo::HasNodeAttr(kAttrSgtJsonInfo, node->cast<CNodePtr>())) {
    MS_LOG(INFO) << "Can not get sgt_json_info attr from node[" << node->fullname_with_scope() << "].";
    return false;
  }
  auto slice_info_str = AnfAlgo::GetNodeAttr<std::string>(node, kAttrSgtJsonInfo);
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
}  // namespace opt
}  // namespace mindspore