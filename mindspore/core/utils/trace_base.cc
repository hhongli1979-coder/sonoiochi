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

#include "utils/trace_base.h"

#include <vector>
#include <string>
#include <utility>
#include <algorithm>

#include "ir/graph_utils.h"

namespace mindspore {
namespace trace {
constexpr auto kSectionPrefix = " - ";

void ReplaceLinefeed(std::string *txt) {
  MS_EXCEPTION_IF_NULL(txt);
  std::vector<int> erases;
  constexpr char cr = '\r';
  constexpr char lf = '\n';
  constexpr char slash = '/';
  for (size_t i = 0; i < txt->length(); i++) {
    if ((*txt)[i] == lf) {
      (*txt)[i] = slash;
    }
    if ((*txt)[i] == cr) {
      (*txt)[i] = slash;
      if (i + 1 < txt->length() && (*txt)[i + 1] == lf) {
        erases.emplace_back(i + 1);
        i++;
      }
    }
  }
  constexpr auto n = 1;
  std::reverse(erases.begin(), erases.end());
  for (const auto &index : erases) {
    txt->erase(index, n);
  }
}

std::string GetDebugInfo(const DebugInfoPtr &info, SourceLineTip tip) {
  if (info == nullptr) {
    return "";
  }
  if (info->location() != nullptr) {
    return info->location()->ToString(tip);
  }
  return "";
}

std::string GetDebugInfo(const DebugInfoPtr &info, const std::string &prefix, SourceLineTip tip) {
  if (info == nullptr) {
    return "";
  }
  auto location = info->location();
  if (location == nullptr) {
    return "";
  }

  auto loc_str = location->ToString(tip);
  if (loc_str.empty()) {
    return "";
  }
  if (tip == kSourceLineTipDiscard) {
    ReplaceLinefeed(&loc_str);
  }
  std::ostringstream oss;
  oss << prefix << loc_str;
  return oss.str();
}

std::string DumpSourceLines(const AnfNodePtr &node, bool has_title) {
  auto vec_source = GetSourceLineList(node);
  if (vec_source.empty()) {
    return "";
  }
  std::ostringstream oss;
  for (auto &src_info : vec_source) {
    oss << src_info;
  }
  if (oss.str().empty()) {
    return "";
  }
  const std::string prefix = has_title ? "#umsg#The Function Call Stack:#umsg#" : "\nThe function call stack:\n";
  return prefix + oss.str();
}

std::string DumpSourceLines(AnfNode *node, bool has_title) {
  if (node == nullptr) {
    MS_LOG(WARNING) << "Node is null";
    return "";
  }
  AnfNodePtr ptr = std::static_pointer_cast<AnfNode>(node->shared_from_this());
  return DumpSourceLines(ptr, has_title);
}

std::vector<LocationPtr> FiltSameLocation(const std::vector<LocationPtr> &location_list) {
  std::vector<LocationPtr> filt_location_list;
  for (auto loc1 : location_list) {
    bool visited = false;
    for (auto loc2 : filt_location_list) {
      if (IsSameLine(loc1, loc2)) {
        visited = true;
        break;
      }
    }

    if (!visited) {
      filt_location_list.emplace_back(loc1);
    }
  }
  return filt_location_list;
}

void GetLocationListStr(const std::vector<LocationPtr> &location_list, std::vector<std::string> *result) {
  MS_EXCEPTION_IF_NULL(result);
  auto locations = FiltSameLocation(location_list);
  for (auto loc : locations) {
    if (loc == nullptr) {
      continue;
    }
    auto loc_str = loc->ToString(kSourceLineTipDiscard);
    ReplaceLinefeed(&loc_str);
    result->emplace_back(loc_str);
  }
}

std::vector<std::string> GetSourceLineList(const AnfNodePtr &node) {
  std::vector<std::string> result;
  if (node == nullptr) {
    return result;
  }
  auto node_debug_info = node->debug_info();
  MS_EXCEPTION_IF_NULL(node_debug_info);

  NodeCodeTrace node_code_trace;
  node_debug_info->GetNodeCodeTrace(&node_code_trace);

  if (node_code_trace.fused_debug_info_set_.empty()) {
    // Get self code trace.
    GetLocationListStr(node_code_trace.self_location_list_, &result);
  } else {
    // Get fused code trace.
    for (auto fused_debug_info : node_code_trace.fused_debug_info_set_) {
      (void)result.emplace_back("Corresponding fused code candidate:");
      NodeCodeTrace fused_node_code_trace;
      fused_debug_info->GetNodeCodeTrace(&fused_node_code_trace);
      GetLocationListStr(fused_node_code_trace.self_location_list_, &result);
    }
  }
  // Get forward code trace.
  for (auto primal_debug_info : node_code_trace.primal_debug_info_set_) {
    (void)result.emplace_back("Corresponding forward code candidate:");
    NodeCodeTrace primal_node_code_trace;
    primal_debug_info->GetNodeCodeTrace(&primal_node_code_trace);
    GetLocationListStr(primal_node_code_trace.self_location_list_, &result);
  }

  return result;
}
}  // namespace trace
}  // namespace mindspore
