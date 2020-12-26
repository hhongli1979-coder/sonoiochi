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
#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_QUANT_PREPROCESSOR_QUANT_NODE_PREPROCESSOR_H
#define MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_QUANT_PREPROCESSOR_QUANT_NODE_PREPROCESSOR_H

#include "include/errorcode.h"
#include "schema/inner/model_generated.h"

namespace mindspore::lite {
class QuantNodePreprocessor {
 public:
  virtual bool DetermineQuantAll(const schema::MetaGraphT &graph, schema::CNodeT *node);
  virtual bool DetermineQuantWeight(const schema::MetaGraphT &graph, schema::CNodeT *node);
  virtual STATUS InferQuantParams(schema::MetaGraphT *graph, const schema::CNodeT &node);
  virtual ~QuantNodePreprocessor() = default;

 protected:
  void UpdateQuantParamsNum(const schema::MetaGraphT &graph, const schema::CNodeT &node);
  size_t input_inited_quant_params_;
  size_t output_inited_quant_params_;
};

class QuantPreprocessorRegister {
 public:
  virtual ~QuantPreprocessorRegister();
  QuantNodePreprocessor *GetQuantPreprocessor(schema::PrimitiveType op_type);
  static QuantPreprocessorRegister *GetInstance();
  void InsertQuantPreprocessorMap(schema::PrimitiveType op_type, QuantNodePreprocessor *preprocessor) {
    register_map_[op_type] = preprocessor;
  }

 private:
  QuantPreprocessorRegister() = default;
  std::unordered_map<schema::PrimitiveType, QuantNodePreprocessor *> register_map_;
};

class RegistryQuantPreprocessor {
 public:
  RegistryQuantPreprocessor(schema::PrimitiveType op_type, QuantNodePreprocessor *preprocessor) {
    QuantPreprocessorRegister::GetInstance()->InsertQuantPreprocessorMap(op_type, preprocessor);
  }
  ~RegistryQuantPreprocessor() = default;
};
}  // namespace mindspore::lite

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_QUANT_PREPROCESSOR_QUANT_NODE_PREPROCESSOR_H
