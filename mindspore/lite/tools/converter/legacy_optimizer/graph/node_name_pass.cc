/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "tools/converter/legacy_optimizer/graph/node_name_pass.h"
#include "tools/converter/converter_context.h"
#include "tools/common/tensor_util.h"
#include <string>

namespace mindspore::lite {
STATUS NodeNamePass::Run(schema::MetaGraphT *graph) {
  if (graph == nullptr) {
    MS_LOG(ERROR) << "graph is nullptr";
    return RET_NULL_PTR;
  }

  string delimiter = "/";
  for (auto &node : graph->nodes) {
    if (node == nullptr || node->primitive == nullptr) {
      MS_LOG(ERROR) << "node or node->primitive is nullptr";
      return RET_NULL_PTR;
    }
    size_t end_pos = node->name.find_last_of(delimiter);
    string name = "";
    if (end_pos != string::npos) {
      name = node->name.substr(end_pos + 1);
    }

    if (node->name.find("Gradients") != std::string::npos) {
      size_t pos = node->name.find(delimiter);
      if (pos != string::npos && pos != end_pos) {
        name.insert(0, node->name.substr(0, pos + 1));
      }
    }

    if (node->name.find("Adam") != std::string::npos || node->name.find("SGD") != std::string::npos
        || node->name.find("ApplyMomentum") != std::string::npos) {
      name.insert(0, "optimizer/");
    }
    node->name = name != "" ? name : node->name;
  }
  return RET_OK;
}
}  // namespace mindspore::lite