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

#ifndef MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_ADD_STREAM_LABEL_PASS_H
#define MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_ADD_STREAM_LABEL_PASS_H

#include "include/backend/optimizer/pass.h"

namespace mindspore {
namespace opt {
class AddStreamLabelPass : public Pass {
 public:
  AddStreamLabelPass() : Pass("AddStreamLabelPass") {
    auto env_var = std::getenv("MULTISTREAM_NODE_LIST");
    MS_LOG(ERROR) << "env_var:" << env_var;
    if (env_var != nullptr) {
        std::string env_var_value(env_var);
        MS_LOG(ERROR) << "env_var value:" << env_var_value;
        std::stringstream ss(env_var_value);
        std::string token;
        while(std::getline(ss, token, ';')) {
        size_t pos = token.find(':');
        if (pos != std::string::npos) {
            std::string key = token.substr(0, pos);
            std::string value = token.substr(pos+1);
            label_node_map_[key] = value;
        }
      }
    }
    for (auto it : label_node_map_) {
        MS_LOG(ERROR) << "key:" << it.first << ", value:" << it.second;
    }
  }
  ~AddStreamLabelPass() override = default;
  bool Run(const FuncGraphPtr &func_graph) override;
 private:
  bool AddStreamLabel(const FuncGraphPtr &func_graph, const CNodePtr &cnode);
  std::map<std::string, std::string> label_node_map_;
};
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_ADJUST_MATMUL_PASS_H
