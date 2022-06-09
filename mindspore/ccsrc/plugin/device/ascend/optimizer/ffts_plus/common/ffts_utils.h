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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTSPLUS_COMMON_FFTS_UTILS_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTSPLUS_COMMON_FFTS_UTILS_H_
#include <string>
#include <vector>
#include <utility>
#include <nlohmann/json.hpp>
#include "base/base.h"
#include "ir/anf.h"
#include "ir/dtype/type_id.h"

namespace mindspore {
namespace opt {
using KernelWithIndex = std::pair<AnfNodePtr, size_t>;

enum ThreadMode : uint32_t {
  kThreadNone = 0,
  kThreadAuto = 1,
  kThreadManual = 2,
};

struct OpCut {
  int32_t split_cut_index = -1;
  int32_t reduce_cut_index = -1;
  int32_t cut_id = -1;
};

struct ThreadSliceInfo {
  uint32_t thread_mode = kThreadNone;
  uint32_t thread_scope_id;
  bool is_first_node = false;  // whether is the first node of slice cluster, means the input node is not sliced
  bool is_last_node = false;   // whether is the last node of slice cluster, means the output node is not sliced
  std::string orig_node;       // fullname of original node
  size_t slice_num = 1;        // total slice size
  uint32_t window_size;        // window size
  size_t slice_id;             // slice index of sliced nodes
  std::vector<OpCut> cut_type;
  std::vector<std::vector<size_t>> orig_input_shapes;           // input shapes of orig node
  std::vector<std::vector<size_t>> orig_output_shapes;          // output shapes of orig node
  std::vector<std::vector<std::vector<size_t>>> input_shapes;   // input shapes of sliced nodes
  std::vector<std::vector<std::vector<size_t>>> output_shapes;  // output shapes of sliced nodes
  // input tensor slice of sliced nodes
  std::vector<std::vector<std::vector<std::pair<size_t, size_t>>>> input_tensor_slices;
  // output tensor slice of sliced nodes
  std::vector<std::vector<std::vector<std::pair<size_t, size_t>>>> output_tensor_slices;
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

bool GetThreadScopeIdFromNode(const AnfNodePtr &node, uint32_t *thread_scope_id);

void GetNodesBuildInfo(const AnfNodePtrList &nodes, std::vector<std::string> *formats,
                       std::vector<TypeId> *device_types, std::vector<std::string> *reshape_types);

AnfNodePtr CopyPrimNodeWithAttrs(const CNodePtr &node);

std::optional<std::string> GetDefaultLibDirPath();

std::optional<std::string> GetCustomLibDirPath();

std::string GetLibDirPath();
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTSPLUS_COMMON_FFTS_UTILS_H_
