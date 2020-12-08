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
#include "tools/converter/parser/tflite/tflite_model_parser.h"
#include <string>
#include <vector>
#include <memory>
#include <algorithm>
#include <utility>
#include "src/param_value_lite.h"
#include "src/common/file_utils.h"

namespace mindspore::lite {

std::unique_ptr<tflite::ModelT> TfliteModelParser::ReadTfliteModel(const char *model_path) {
  size_t size = 0;
  tflite_model_buf_ = ReadFile(model_path, &size);
  if (tflite_model_buf_ == nullptr) {
    MS_LOG(ERROR) << "the file buffer is nullptr";
    return nullptr;
  }
  flatbuffers::Verifier verify((const uint8_t *)tflite_model_buf_, size);
  if (!tflite::VerifyModelBuffer(verify)) {
    MS_LOG(ERROR) << "the buffer is invalid and fail to create graph";
    return nullptr;
  }
  return tflite::UnPackModel(tflite_model_buf_);
}

FuncGraphPtr TfliteModelParser::Parse(const converter::Flags *config) {
  if (config == nullptr) {
    MS_LOG(ERROR) << "config is nullptr.";
    return nullptr;
  }
  auto model_file = config->modelFile;
  // load graph
  tflite_model_ = ReadTfliteModel(model_file.c_str());
  if (tflite_model_ == nullptr) {
    MS_LOG(ERROR) << "read tflite model failed";
    ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_GRAPH_FILE_ERR);
    return nullptr;
  }

  if (tflite_model_->subgraphs.empty()) {
    MS_LOG(ERROR) << "read tflite model subgraphs failed";
    ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_GRAPH_FILE_ERR);
    return nullptr;
  }
  func_graph_ = std::make_shared<FuncGraph>();

  auto status = ConvertGraphInputs();
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Convert graph inputs failed.";
    ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
    return nullptr;
  }

  status = ConvertOps(config);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Convert ops failed.";
    ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
    return nullptr;
  }

  status = ConvertGraphOutputs();
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Convert graph outputs failed.";
    ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
    return nullptr;
  }
  return func_graph_;
}

STATUS TfliteModelParser::ConvertOps(const converter::Flags *config, int sub_graph_index) {
  const auto &tflite_subgraph = tflite_model_->subgraphs[sub_graph_index];
  const auto &tflite_model_buffers = tflite_model_->buffers;
  NoSupportOp::GetInstance()->SetFmkType("TFLITE");
  STATUS status = RET_OK;
  int op_idx = 0;
  for (auto &op : tflite_subgraph->operators) {
    auto tflite_op_type = (tflite_model_->operator_codes[op->opcode_index])->builtin_code;
    auto op_type = GetMSOpType(tflite_op_type);
    auto op_name = op_type + "-" + std::to_string(op_idx);
    op_idx++;
    // parse primitive
    auto node_parser = TfliteNodeParserRegistry::GetInstance()->GetNodeParser(tflite_op_type);
    if (node_parser == nullptr) {
      NoSupportOp::GetInstance()->InsertOp(op_type);
      status = (status == RET_OK ? RET_NOT_FIND_OP : status);
      continue;
    }

    if (status != RET_OK) {
      continue;
    }

    auto primitiveC = node_parser->ParseLitePrimitive(op, tflite_model_);
    if (primitiveC == nullptr) {
      MS_LOG(ERROR) << "parse node " << op_name << " parser failed";
      continue;
    }

    status = ConvertOpQuantParams(op.get(), primitiveC, sub_graph_index);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "convert " << op_name << " quant param failed.";
      return status;
    }

    std::vector<AnfNodePtr> op_inputs = {NewValueNode(std::shared_ptr<lite::PrimitiveC>(primitiveC))};
    status = node_parser->ParseOpSubGraph(config, tflite_model_->subgraphs.size(), op_inputs);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "convert " << op_name << " subgraph failed.";
      return status;
    }
    // parse inputs
    for (auto input_idx : op->inputs) {
      if (input_idx < 0) {
        input_idx += tflite_subgraph->tensors.size();
      }
      const auto &input_tensor = tflite_subgraph->tensors[input_idx];
      if (nodes_.find(input_idx) != nodes_.end()) {
        op_inputs.emplace_back(nodes_.at(input_idx));
        continue;
      }
      // const tensor
      if (!tflite_model_buffers.at(input_tensor->buffer)->data.empty()) {
        auto parameter = func_graph_->add_parameter();
        status = ConvertConstTensor(input_tensor.get(), parameter.get(), sub_graph_index);
        if (status != RET_OK) {
          MS_LOG(ERROR) << "convert " << op_name << " node: " << input_idx << " const node failed.";
          return status;
        }
        op_inputs.emplace_back(parameter);
        nodes_.insert(std::pair(input_idx, parameter));
        continue;
      }
      MS_LOG(WARNING) << "tensor " << input_idx << " is neither a node output nor a weight tensor.";
    }
    auto new_cnode = func_graph_->NewCNode(op_inputs);
    new_cnode->set_fullname_with_scope(op_name);

    // parse outputs
    status = ConvertOutputTensor(op.get(), new_cnode, sub_graph_index);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "Convert output tensors for " << new_cnode->fullname_with_scope() << " failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
      return status;
    }
  }
  return status;
}

STATUS TfliteModelParser::ConvertOpQuantParams(const tflite::OperatorT *op, lite::PrimitiveC *primitiveC,
                                               int sub_graph_index) {
  const auto &tflite_subgraph = tflite_model_->subgraphs[sub_graph_index];
  for (auto input_idx : op->inputs) {
    if (input_idx < 0) {
      input_idx += tflite_subgraph->tensors.size();
    }
    const auto &input_tensor = tflite_subgraph->tensors[input_idx];
    std::vector<schema::QuantParamT> quant_params;
    for (size_t i = 0; i < input_tensor->quantization->scale.size(); i++) {
      std::unique_ptr<schema::QuantParamT> quant_param = std::make_unique<QuantParamT>();
      if (!input_tensor->quantization->scale.empty()) {
        quant_param->scale = input_tensor->quantization->scale[i];
      }

      if (!input_tensor->quantization->zero_point.empty()) {
        quant_param->zeroPoint = input_tensor->quantization->zero_point[i];
      }

      if (!input_tensor->quantization->min.empty()) {
        quant_param->min = input_tensor->quantization->min[i];
      }

      if (!input_tensor->quantization->max.empty()) {
        quant_param->max = input_tensor->quantization->max[i];
      }
      quant_param->inited = true;
      quant_params.emplace_back(*std::move(quant_param));
    }
    primitiveC->AddInputQuantParam(quant_params);
  }
  for (auto output_idx : op->outputs) {
    if (output_idx < 0) {
      output_idx += tflite_subgraph->tensors.size();
    }
    const auto &output_tensor = tflite_subgraph->tensors.at(output_idx);
    std::vector<schema::QuantParamT> quant_params;
    for (size_t i = 0; i < output_tensor->quantization->scale.size(); i++) {
      std::unique_ptr<schema::QuantParamT> quant_param = std::make_unique<QuantParamT>();
      if (!output_tensor->quantization->scale.empty()) {
        quant_param->scale = output_tensor->quantization->scale[i];
      }

      if (!output_tensor->quantization->zero_point.empty()) {
        quant_param->zeroPoint = output_tensor->quantization->zero_point[i];
      }

      if (!output_tensor->quantization->min.empty()) {
        quant_param->min = output_tensor->quantization->min[i];
      }

      if (!output_tensor->quantization->max.empty()) {
        quant_param->max = output_tensor->quantization->max[i];
      }
      quant_param->inited = true;
      quant_params.emplace_back(*std::move(quant_param));
    }
    primitiveC->AddOutputQuantParam(quant_params);
  }
  return RET_OK;
}

STATUS TfliteModelParser::ConvertGraphInputs(int sub_graph_index) {
  const auto &tflite_subgraph = tflite_model_->subgraphs[sub_graph_index];
  for (auto tflite_graph_input : tflite_subgraph->inputs) {
    if (tflite_graph_input < 0) {
      tflite_graph_input = tflite_graph_input + tflite_subgraph->tensors.size();
    }
    auto parameter = func_graph_->add_parameter();
    const auto &tensor = tflite_subgraph->tensors.at(tflite_graph_input);
    std::vector<int64_t> shape_vector;
    (void)std::transform(tensor->shape.begin(), tensor->shape.end(), std::back_inserter(shape_vector),
                         [](const int32_t &value) { return static_cast<int64_t>(value); });
    auto type_ptr = TypeIdToType(GetTfliteDataType(tensor->type));
    auto abstract_tensor = std::make_shared<abstract::AbstractTensor>(type_ptr, shape_vector);
    parameter->set_abstract(abstract_tensor);
    //    parameter->set_name("graph_input_" + std::to_string(tflite_graph_input) + "_parameter");
    parameter->set_name("graph_" + std::to_string(sub_graph_index) + "_input_" + std::to_string(tflite_graph_input) +
                        "_parameter");
    MS_LOG(WARNING) << "input name: " << parameter->name();
    nodes_.insert(std::pair(tflite_graph_input, parameter));
  }
  return RET_OK;
}
STATUS TfliteModelParser::ConvertGraphOutputs(int sub_graph_index) {
  const auto &tflite_subgraph = tflite_model_->subgraphs[sub_graph_index];
  if (tflite_subgraph->outputs.size() > 1) {
    std::vector<AnfNodePtr> make_tuple_inputs;
    auto make_tuple_prim_ptr = GetMakeTuplePrim();
    if (make_tuple_prim_ptr == nullptr) {
      MS_LOG(ERROR) << "GetMakeTuplePrim return nullptr";
      return RET_NULL_PTR;
    }
    auto make_tuple_prim = NewValueNode(make_tuple_prim_ptr);
    make_tuple_inputs.emplace_back(make_tuple_prim);
    for (auto outputNode : tflite_subgraph->outputs) {
      outputNode = outputNode < 0 ? outputNode + tflite_subgraph->tensors.size() : outputNode;
      auto cnode = nodes_.at(outputNode);
      if (nullptr == cnode) {
        MS_LOG(ERROR) << "Can't find input node.";
        return RET_NOT_FIND_OP;
      }
      make_tuple_inputs.emplace_back(cnode);
    }
    auto make_tuple_cnode = func_graph_->NewCNode(make_tuple_inputs);
    make_tuple_cnode->set_fullname_with_scope("return tuple");

    std::vector<AnfNodePtr> op_inputs;
    auto return_prim_ptr = GetReturnPrim();
    if (return_prim_ptr == nullptr) {
      MS_LOG(ERROR) << "GetReturnPrim return nullptr";
      return RET_NULL_PTR;
    }
    auto value_node = NewValueNode(return_prim_ptr);
    op_inputs.emplace_back(value_node);
    op_inputs.emplace_back(make_tuple_cnode);
    auto cnode = func_graph_->NewCNode(op_inputs);
    cnode->set_fullname_with_scope("return");
    func_graph_->set_return(cnode);
  } else {
    auto returnPrim = GetReturnPrim();
    if (returnPrim == nullptr) {
      MS_LOG(ERROR) << "GetReturnPrim return nullptr";
      return RET_NULL_PTR;
    }
    int outputNode = tflite_subgraph->outputs.front() < 0
                       ? static_cast<int>(tflite_subgraph->outputs.front() + tflite_subgraph->tensors.size())
                       : static_cast<int>(tflite_subgraph->outputs.front());
    auto valueNode = NewValueNode(returnPrim);
    std::vector<AnfNodePtr> op_inputs{valueNode};
    auto cnode = nodes_.at(outputNode);
    if (nullptr == cnode) {
      MS_LOG(ERROR) << "Can't find input node.";
      return RET_NOT_FIND_OP;
    }
    op_inputs.emplace_back(cnode);
    auto returnCnode = func_graph_->NewCNode(op_inputs);
    returnCnode->set_fullname_with_scope("return");
    func_graph_->set_return(returnCnode);
  }
  return RET_OK;
}

STATUS TfliteModelParser::ConvertConstTensor(const tflite::TensorT *tensor, Parameter *parameter, int sub_graph_index) {
  const auto &tfliteModelBuffers = tflite_model_->buffers;
  auto type_ptr = TypeIdToType(GetTfliteDataType(tensor->type));
  std::vector<int64_t> shape_vector;
  (void)std::transform(tensor->shape.begin(), tensor->shape.end(), std::back_inserter(shape_vector),
                       [](const int32_t &value) { return static_cast<int64_t>(value); });
  auto abstract_tensor = std::make_shared<abstract::AbstractTensor>(type_ptr, shape_vector);
  parameter->set_abstract(abstract_tensor);
  parameter->set_name("graph_" + std::to_string(sub_graph_index) + "_const_" + std::to_string(nodes_.size() - 1) +
                      "_parameter");

  ParamValueLitePtr param_value = std::make_shared<ParamValueLite>();
  MS_ASSERT(param_value != nullptr);
  param_value->set_tensor_shape(tensor->shape);
  param_value->set_tensor_type(GetTfliteDataType(tensor->type));
  param_value->set_format(schema::Format::Format_NHWC);
  const auto &data = tfliteModelBuffers.at(tensor->buffer)->data;
  if (!data.empty()) {
    auto size = data.size();
    char *tensor_data = new (std::nothrow) char[size];
    if (tensor_data == nullptr) {
      MS_LOG(ERROR) << "new char[] failed";
      return RET_MEMORY_FAILED;
    }
    std::memcpy(tensor_data, data.data(), size);
    param_value->SetTensorData(tensor_data, size);
  }
  parameter->set_default_param(param_value);
  return RET_OK;
}

STATUS TfliteModelParser::ConvertOutputTensor(const tflite::OperatorT *op, const CNodePtr &dst_cnode,
                                              int sub_graph_index) {
  if (op == nullptr) {
    MS_LOG(ERROR) << "op is null, get output tensor failed.";
    return RET_NULL_PTR;
  }

  if (dst_cnode == nullptr) {
    MS_LOG(ERROR) << "parameter is null, get output tensor failed.";
    return RET_NULL_PTR;
  }
  const auto &tflite_subgraph = tflite_model_->subgraphs[sub_graph_index];
  if (op->outputs.size() == 1) {
    size_t output_idx =
      op->outputs.front() < 0 ? tflite_subgraph->tensors.size() + op->outputs.front() : op->outputs.front();
    const auto &tensor = tflite_subgraph->tensors.at(output_idx);
    std::vector<int64_t> shape_vector;
    (void)std::transform(tensor->shape.begin(), tensor->shape.end(), std::back_inserter(shape_vector),
                         [](const int32_t &value) { return static_cast<int64_t>(value); });
    auto type_ptr = TypeIdToType(GetTfliteDataType(tensor->type));
    dst_cnode->set_abstract(std::make_shared<abstract::AbstractTensor>(type_ptr, shape_vector));
    nodes_.insert(std::pair(op->outputs.front(), dst_cnode));
  } else {
    AbstractBasePtrList abstract_list;
    int op_idx = 0;
    for (auto output_idx : op->outputs) {
      if (output_idx < 0) {
        output_idx = output_idx + tflite_subgraph->tensors.size();
      }
      const auto &tensor = tflite_subgraph->tensors.at(output_idx);
      std::vector<int64_t> shape_vector;
      (void)std::transform(tensor->shape.begin(), tensor->shape.end(), std::back_inserter(shape_vector),
                           [](const int32_t &value) { return static_cast<int64_t>(value); });
      auto type_ptr = TypeIdToType(GetTfliteDataType(tensor->type));
      abstract_list.emplace_back(std::make_shared<abstract::AbstractTensor>(type_ptr, shape_vector));
      auto tuple_get_item_prim_ptr = GetTupleGetItemPrim();
      if (tuple_get_item_prim_ptr == nullptr) {
        MS_LOG(ERROR) << "GetTupleGetItemPrim return nullptr";
        return RET_NULL_PTR;
      }
      auto tuple_get_item_prim = NewValueNode(tuple_get_item_prim_ptr);
      auto get_item_value = NewValueNode(MakeValue<int>(op_idx));
      std::vector<AnfNodePtr> inputs{tuple_get_item_prim, dst_cnode, get_item_value};
      CNodePtr get_item_cnode = func_graph_->NewCNode(inputs);
      get_item_cnode->set_fullname_with_scope(dst_cnode->fullname_with_scope() + "_getitem_" + std::to_string(op_idx));
      nodes_.insert(std::pair(output_idx, get_item_cnode));
      op_idx++;
    }
    dst_cnode->set_abstract(std::make_shared<abstract::AbstractTuple>(abstract_list));
  }
  return RET_OK;
}
MetaGraphT *TfliteModelParser::ParseToFb(const std::string &model_file, const std::string &weight_file,
                                         const QuantType &quant_type) {
  return nullptr;
}
}  // namespace mindspore::lite
