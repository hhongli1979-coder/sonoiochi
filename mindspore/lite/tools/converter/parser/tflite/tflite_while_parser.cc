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
 * distributed under the License is distributed on an AS
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <vector>
#include <memory>
#include <utility>
#include "tools/converter/parser/tflite/tflite_while_parser.h"
#include "tools/converter/parser/tflite/tflite_model_parser.h"
#include "tools/anf_exporter/anf_exporter.h"
#include "ir/manager.h"

namespace mindspore {
namespace lite {
PrimitiveC *TfliteWhileParser::ParseLitePrimitive(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                  const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto primitive = std::make_unique<schema::PrimitiveT>();
  if (primitive == nullptr) {
    MS_LOG(ERROR) << "primitive is null";
    return nullptr;
  }

  std::unique_ptr<schema::WhileT> attr = std::make_unique<schema::WhileT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return nullptr;
  }

  const auto &tflite_attr = tflite_op->builtin_options.AsWhileOptions();
  if (tflite_attr == nullptr) {
    MS_LOG(ERROR) << "get op while attr failed";
    return nullptr;
  }

  attr->condSubgraphIndex = tflite_attr->cond_subgraph_index;
  attr->bodySubgraphIndex = tflite_attr->body_subgraph_index;

  sub_graph_index_.push_back(tflite_attr->cond_subgraph_index);
  sub_graph_index_.push_back(tflite_attr->body_subgraph_index);

  primitive->value.type = schema::PrimitiveType_While;
  primitive->value.value = attr.release();
  return PrimitiveC::Create(primitive.release());
}

STATUS TfliteWhileParser::ParseOpSubGraph(const converter::Flags *config, const int sub_graph_size,
                                          std::vector<AnfNodePtr> &op_inputs) {
  MS_LOG(WARNING) << "ParseOpSubGraph begin";

  auto model_file = config->modelFile;
  for (size_t i = 0; i < sub_graph_index_.size(); i++) {
    auto sub_graph_index = sub_graph_index_[i];
    auto sub_graph_parser = std::make_shared<TfliteModelParser>();
    std::unique_ptr<tflite::ModelT> tflite_model = sub_graph_parser->ReadTfliteModel(model_file.c_str());
    if (tflite_model == nullptr) {
      return RET_ERROR;
    }
    sub_graph_parser->SetModel(std::move(tflite_model));

    auto func_graph = std::make_shared<FuncGraph>();
    sub_graph_parser->SetFuncGraph(func_graph);

    auto status = sub_graph_parser->ConvertGraphInputs(sub_graph_index);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "Convert graph inputs failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
      return status;
    }

    status = sub_graph_parser->ConvertOps(config, sub_graph_index);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "Convert ops failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
      return status;
    }

    status = sub_graph_parser->ConvertGraphOutputs(sub_graph_index);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "Convert graph outputs failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
      return status;
    }

    auto anfTransform = std::make_shared<AnfTransform>();
    func_graph = anfTransform->Transform(func_graph, config);
    func_graph->set_flag("HasTransformed", true);

    if (config->manager == nullptr) {
      const_cast<converter::Flags *>(config)->manager = Manage(func_graph);
    }
    func_graph->set_manager(config->manager);

    MS_LOG(WARNING) << "ParseOpSubGraph end";

    auto value_node = std::make_shared<ValueNode>(func_graph);
    op_inputs.push_back(value_node);
  }
  return RET_OK;
}

TfliteNodeRegister g_tfliteWhileParser(tflite::BuiltinOperator_WHILE, new TfliteWhileParser());
}  // namespace lite
}  // namespace mindspore
