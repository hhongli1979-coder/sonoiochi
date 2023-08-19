/**
 * Copyright 2019-2023 Huawei Technologies Co., Ltd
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

#include "utils/label.h"
#include "utils/trace_info.h"

namespace mindspore {
namespace label_manage {
static const TraceLabelType global_trace_type = (common::GetEnv("MS_DEV_TRACE_LABEL_WITH_UNIQUE_ID") == "1")
                                                  ? TraceLabelType::kWithUniqueId
                                                  : TraceLabelType::kShortSymbol;
TraceLabelType GetGlobalTraceLabelType() { return global_trace_type; }

struct NameWithTrace {
  std::string name;
  std::vector<std::string> trace_labels;
};

static std::string GetTraceName(const TraceInfoPtr &trace_info, TraceLabelType trace_label) {
  switch (trace_label) {
    case TraceLabelType::kShortSymbol:
      return trace_info->symbol();
    case TraceLabelType::kFullName:
      return "_" + trace_info->full_name() + "_";
    default:
      return "";
  }
}

NameWithTrace RootName(const DebugInfoPtr &debug_info, TraceLabelType trace_label) {
  MS_EXCEPTION_IF_NULL(debug_info);
  NameWithTrace trace_name{};
  auto trace_info = debug_info->trace_info();
  while (trace_info != nullptr) {
    // find debug info after Resolve/ExpandJ/GenMetaFuncGraph, it is a new node
    if (trace_info->isa<TraceResolve>() || trace_info->isa<TraceExpandJ>() ||
        trace_info->isa<TraceGenMetaFuncGraph>() || trace_info->isa<TraceGenerateVarArg>() ||
        trace_info->isa<TraceGenerateKwArg>()) {
      break;
    }
    trace_name.trace_labels.push_back(GetTraceName(trace_info, trace_label));
    trace_info = trace_info->trace_info();
  }

  if (!debug_info->name().empty()) {
    trace_name.name = debug_info->name();
  } else {
    trace_name.name = debug_info->debug_name();
  }
  return trace_name;
}

std::string CombineTraceTypes(const std::string &root_name, const std::vector<std::string> &trace_labels) {
  std::string tags = "";
  for (auto &itr : trace_labels) {
    std::string symbol = itr;
    tags = tags + symbol;
  }
  return tags + root_name;
}

// get the label name of the node debug info
std::string LabelString(const DebugInfoPtr &debug_info, TraceLabelType trace_label) {
  NameWithTrace trace_name = RootName(debug_info, trace_label);
  return CombineTraceTypes(trace_name.name, trace_name.trace_labels);
}

std::string CombineUniqueID(const DebugInfoPtr &debug_info) {
  MS_EXCEPTION_IF_NULL(debug_info);
  auto trace_info = debug_info->trace_info();
  std::string label = "";
  while (trace_info != nullptr) {
    label = label + "_" + trace_info->full_name() + "_";
  }
  if (!debug_info->name().empty()) {
    label = label + debug_info->name();
  } else {
    label = label + "U" + std::to_string(debug_info->get_id());
  }
  return label;
}

// get trace with unique id chain
std::string LabelStringUnique(const DebugInfoPtr &debug_info) { return CombineUniqueID(debug_info); }

std::string Label(const DebugInfoPtr &debug_info, TraceLabelType trace_label) {
  if ((GetGlobalTraceLabelType() == TraceLabelType::kWithUniqueId)) {
    return LabelStringUnique(debug_info);
  }
  return LabelString(debug_info, trace_label);
}
}  // namespace label_manage
}  // namespace mindspore
