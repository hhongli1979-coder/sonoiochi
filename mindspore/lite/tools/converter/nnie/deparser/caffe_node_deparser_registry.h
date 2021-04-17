/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_CAFFE_NODE_DEPARSER_REGISTRY_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_CAFFE_NODE_DEPARSER_REGISTRY_H_

#include <vector>
#include <string>
#include <unordered_map>

#include "tools/converter/nnie/deparser/caffe_node_deparser.h"

namespace mindspore {
namespace lite {
class CaffeNodeDeparserRegistry {
 public:
  CaffeNodeDeparserRegistry();

  virtual ~CaffeNodeDeparserRegistry();

  static CaffeNodeDeparserRegistry *GetInstance();

  CaffeNodeDeparser *GetNodeDeparser(const std::string &name);

  std::unordered_map<std::string, CaffeNodeDeparser *> deparsers;
};

class CaffeNodeDeparserRegistrar {
 public:
  CaffeNodeDeparserRegistrar(const std::string &op_type_name, CaffeNodeDeparser *deparser) {
    CaffeNodeDeparserRegistry::GetInstance()->deparsers[op_type_name] = deparser;
  }
  ~CaffeNodeDeparserRegistrar() = default;
};
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_CAFFE_NODE_DEPARSER_REGISTRY_H_
