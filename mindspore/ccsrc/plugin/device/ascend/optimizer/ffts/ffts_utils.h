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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTS_UTILS_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTS_UTILS_H_
#include <string>
#include <vector>
#include <utility>
#include <nlohmann/json.hpp>
#include "base/base.h"
#include "ir/anf.h"

namespace mindspore {
namespace opt {
using KernelWithIndex = std::pair<AnfNodePtr, size_t>;

enum ThreadMode : uint32_t {
  NONE = 0,
  AUTO,
  MANUAL,
};

struct OpCut {
  int split_cut_index = -1;
  int reduce_cut_index = -1;
  int cut_id = -1;
};

struct ThreadSliceInfo {
  uint32_t thread_mode;
  uint32_t thread_scope_id;
  // size_t node_num_in_scope;
  bool is_input_node_in_scope;
  bool is_output_node_in_scope;
  bool is_first_node;     // whether is the first node of slice cluster, means the input node is not sliced
  bool is_last_node;      // whether is the last node of slice cluster, means the output node is not sliced
  std::string orig_node;  // fullname of original node
  size_t slice_num;       // total slice size
  uint32_t window_size;   // window size
  size_t slice_id;        // slice index of sliced nodes
  std::vector<OpCut> cut_type;
  std::vector<std::vector<size_t>> orig_input_shape;                         // input shapes of orig node
  std::vector<std::vector<size_t>> orig_output_shape;                        // output shapes of orig node
  std::vector<std::vector<std::pair<size_t, size_t>>> input_tensor_slices;   // input tensor slice of sliced nodes
  std::vector<std::vector<std::pair<size_t, size_t>>> output_tensor_slices;  // output tensor slice of sliced nodes
  // control dependencies, vector size of slice_num : vector size of input_control_num : {input_node_name,
  // input_node_sliceidx}
  std::vector<std::vector<std::pair<std::string, size_t>>> dependencies;
};

void from_json(const nlohmann::json &json, OpCut &value);

void to_json(nlohmann::json &json, const OpCut &value);

void from_json(const nlohmann::json &json, ThreadSliceInfo &value);

void to_json(nlohmann::json &json, const ThreadSliceInfo &value);

std::string ThreadSliceInfoDebugString(const ThreadSliceInfo &slice_info);

void SetThreadSliceInfoToNode(const AnfNodePtr &node, const ThreadSliceInfo &slice_info);

bool GetThreadSliceInfoFromNode(const AnfNodePtr &node, ThreadSliceInfo *slice_info);

void GetPhonySplitOutputNode(const AnfNodePtr &node, std::vector<KernelWithIndex> *split_node_list);

void GetPhonySplitOutputInfo(const AnfNodePtr &node, std::vector<std::tuple<size_t, int64_t, int64_t>> *split_info);

void AssignPhonySplitAttr(const AnfNodePtr &node);
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTS_UTILS_H_