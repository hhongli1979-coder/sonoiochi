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

#ifndef MINDSPORE_ANF_NODE_PARSER_REGISTRY_H
#define MINDSPORE_ANF_NODE_PARSER_REGISTRY_H
#include "tools/converter/parser/anf/anf_node_parser.h"
#include <unordered_map>
#include <string>
namespace mindspore::lite {
class AnfNodeParserRegistry {
 public:
  AnfNodeParserRegistry() = default;
  virtual ~AnfNodeParserRegistry() = default;
  static AnfNodeParserRegistry *GetInstance();
  AnfNodeParser *GetNodeParser(const std::string &name);
  void SetNodeParser(const std::string &name, AnfNodeParser *parser);

 private:
  std::unordered_map<std::string, AnfNodeParser *> parsers;
};

class AnfNodeParserRegistrar {
 public:
  AnfNodeParserRegistrar(const std::string &name, AnfNodeParser *parser) {
    AnfNodeParserRegistry::GetInstance()->SetNodeParser(name, parser);
  }
};
}  // namespace mindspore::lite

#endif  // MINDSPORE_ANF_NODE_PARSER_REGISTRY_H
