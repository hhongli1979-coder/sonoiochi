/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MODEL_PARSER_H
#define MINDSPORE_LITE_TOOLS_CONVERTER_MODEL_PARSER_H
#include <google/protobuf/message.h>
#include <string>
#include <memory>
#include <unordered_map>
#include "schema/inner/model_generated.h"
#include "ir/anf.h"
#include "ir/func_graph.h"
#include "tools/converter/converter_context.h"
#include "tools/converter/converter_flags.h"
#include "tools/converter/quant_param_holder.h"

namespace mindspore::lite {
using namespace schema;
class ModelParser {
 public:
  ModelParser() = default;
  virtual ~ModelParser() = default;

  virtual FuncGraphPtr Parse(const std::string &model_file, const std::string &weight_file,
                             const QuantType &quant_type) = 0;
};

class ModelParserRegistry {
 public:
  ModelParserRegistry() = default;
  ~ModelParserRegistry();

  static ModelParserRegistry *GetInstance();
  ModelParser *GetModelParser(const std::string &fmk);
  void RegParser(const std::string &type, const std::string &fmk, ModelParser *parser);

  std::unordered_map<std::string, ModelParser *> parsers_;
};

class ModelRegistrar {
 public:
  ModelRegistrar(const std::string &type, const std::string &fmk, ModelParser *parser) {
    ModelParserRegistry::GetInstance()->RegParser(type, fmk, parser);
  }
  ~ModelRegistrar() = default;
};

#define REG_MODEL_PARSER(type, fmk, parser) \
  static ModelRegistrar g_##type##fmk##ModelParserReg(#type, #fmk, new parser());
}  // namespace mindspore::lite

#endif
