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
#ifndef LITE_TFLITE_MODEL_PARSER_H
#define LITE_TFLITE_MODEL_PARSER_H

#include <string>
#include <unordered_map>
#include <memory>
#include <vector>
#include "tools/converter/model_parser.h"
#include "tools/converter/parser/tflite/tflite_node_parser_registry.h"
#include "tools/common/tensor_util.h"

namespace mindspore::lite {
class TfliteModelParser : public ModelParser {
 public:
  TfliteModelParser() = default;

  ~TfliteModelParser() override = default;

  FuncGraphPtr Parse(const std::string &model_file, const std::string &weight_file,
                     const QuantType &quant_type) override;
  MetaGraphT *ParseToFb(const std::string &model_file, const std::string &weight_file,
                        const QuantType &quant_type) override;

 private:
  FuncGraphManagerPtr fg_mng_ = nullptr;
  std::unordered_map<int, AnfNodePtr> nodes_;
  std::unique_ptr<tflite::ModelT> tflite_model_;
  FuncGraphPtr func_graph_;
  char *tflite_model_buf_ = nullptr;
  std::vector<FuncGraphPtr> func_graphs_;
  std::unique_ptr<tflite::ModelT> ReadTfliteModel(const char *model_path);
  STATUS ConvertConstTensor(const tflite::TensorT *tensor, Parameter *parameter);
  STATUS ConvertOutputTensor(const tflite::OperatorT *op, const CNodePtr &dst_cnode, int sub_graph_index);
  STATUS ConvertOpQuantParams(const tflite::OperatorT *op, lite::PrimitiveC *primitive_c, int sub_graph_index);
  STATUS ConvertOps(int sub_graph_index);
  STATUS ConvertGraphInputs(int sub_graph_index);
  STATUS ConvertGraphOutputs(int sub_graph_index);
  STATUS SetTensorQuantParam(const tflite::TensorT *tflite_tensor, std::vector<QuantParamT> *quant_params);
  STATUS PostProcessWhile();
  FuncGraphPtr ConvertSubGraph(int sub_graph_index);
  std::vector<CNodePtr> while_nodes_ = {};
};
}  // namespace mindspore::lite
#endif  // LITE_TFLITE_MODEL_PARSER_H
