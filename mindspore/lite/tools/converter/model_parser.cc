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

#include "tools/converter/model_parser.h"
#include <string>
#include <unordered_map>

namespace mindspore {
namespace lite {
ModelParserRegistry::~ModelParserRegistry() {
  for (auto iter : parsers_) {
    if (iter.second != nullptr) {
      delete iter.second;
      iter.second = nullptr;
    }
  }
}

ModelParserRegistry *ModelParserRegistry::GetInstance() {
  static ModelParserRegistry instance;
  return &instance;
}

ModelParser *ModelParserRegistry::GetModelParser(const std::string &fmk) {
  auto it = parsers_.find(fmk);
  if (it != parsers_.end()) {
    return it->second;
  }
  return nullptr;
}

void ModelParserRegistry::RegParser(const std::string &type, const std::string &fmk, ModelParser *parser) {
  auto instance = ModelParserRegistry::GetInstance();
  if (instance->GetModelParser(fmk) == nullptr || type != "Builtin") {
    instance->parsers_[fmk] = parser;
  } else {
    MS_LOG(ERROR) << "There has been built-in modelParser for fmk=" << fmk;
  }
}

}  // namespace lite
}  // namespace mindspore
