
/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "mindspore/core/utils/trace_info.h"
#include "mindspore/core/utils/info.h"

namespace mindspore {
TraceInfo::TraceInfo(const DebugInfoPtr &info) : debug_info_(info) {
  // Set node debug info name once.
  if (info != nullptr && info->name().empty()) {
    auto node_debug_info = std::dynamic_pointer_cast<NodeDebugInfo>(info);
    if (node_debug_info != nullptr && node_debug_info->node() != nullptr) {
      (void)node_debug_info->debug_name();
    }
  }
}

void TraceInfo::set_debug_info(const DebugInfoPtr &info) {
  if (IS_OUTPUT_ON(mindspore::kDebug)) {
    auto node_debug_info = std::dynamic_pointer_cast<NodeDebugInfo>(info);
    if (node_debug_info != nullptr && node_debug_info->node() == nullptr) {
      MS_LOG(DEBUG) << "Not bound debug info node. " << name();
    }
  }
  debug_info_ = info;
}
}  // namespace mindspore
