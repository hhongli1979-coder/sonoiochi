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

#include <cfloat>
#include "tools/lite/converter/parser/onnx/onnx_model_parser.h"
#include <tools/lite/converter/common/graph_util.h>
#include "common/utils.h"

namespace mindspore {
namespace lite {
OnnxModelParser::OnnxModelParser() = default;
OnnxModelParser::~OnnxModelParser() = default;

const static std::unordered_map<int, mindspore::predict::DataType> TYPE_MAP = {
  {onnx::TensorProto_DataType_INT8, mindspore::predict::DataType_DT_INT8},
  {onnx::TensorProto_DataType_UINT8, mindspore::predict::DataType_DT_UINT8},
  {onnx::TensorProto_DataType_INT16, mindspore::predict::DataType_DT_INT16},
  {onnx::TensorProto_DataType_INT32, mindspore::predict::DataType_DT_INT32},
  {onnx::TensorProto_DataType_UINT32, mindspore::predict::DataType_DT_UINT32},
  {onnx::TensorProto_DataType_INT64, mindspore::predict::DataType_DT_INT64},
  {onnx::TensorProto_DataType_FLOAT16, mindspore::predict::DataType_DT_FLOAT16},
  {onnx::TensorProto_DataType_FLOAT, mindspore::predict::DataType_DT_FLOAT}};

mindspore::predict::DataType OnnxModelParser::GetDateTypeFromOnnx(onnx::TensorProto_DataType onnx_type) {
  auto iter = TYPE_MAP.find(onnx_type);
  if (iter == TYPE_MAP.end()) {
    return DataType_DT_UNDEFINED;
  }
  return iter->second;
}

std::vector<int32_t> OnnxModelParser::GetDimsFromOnnxValue(const onnx::ValueInfoProto &onnx_value) {
  std::vector<int32_t> dims;
  const auto shape_info = onnx_value.type().tensor_type().shape();
  for (const auto &it : onnx_value.type().tensor_type().shape().dim()) {
    dims.emplace_back(it.dim_value());
  }
  return dims;
}

STATUS OnnxModelParser::ReadOnnxModelFromBinary(const std::string &modelFile, google::protobuf::Message *onnx_model) {
  std::unique_ptr<char> onnx_file(new (std::nothrow) char[PATH_MAX]{0});
  if (realpath(modelFile.c_str(), onnx_file.get()) == nullptr) {
    //MS_LOGE("get realpath %s fail", modelFile.c_str());
    return RET_ERROR;
  }
  int fd = open(onnx_file.get(), O_RDONLY);
  google::protobuf::io::FileInputStream input(fd);
  google::protobuf::io::CodedInputStream code_input(&input);
  code_input.SetTotalBytesLimit(INT_MAX, 536870912);
  bool ret = onnx_model->ParseFromCodedStream(&code_input);
  if (!ret) {
    //MS_LOGE("load onnx file failed");
    return RET_ERROR;
  }
  (void)close(fd);
  return RET_OK;
}

STATUS OnnxModelParser::SetGraphConstTensor(const onnx::GraphProto &onnx_graph, TensorCache *tensor_cache) {
  //MS_LOGD("set onnx constant tensors");
  for (const auto &onnx_const_value : onnx_graph.initializer()) {
    std::vector<int32_t> dims;
    std::copy(onnx_const_value.dims().begin(), onnx_const_value.dims().end(), std::back_inserter(dims));
    auto data_type = GetDateTypeFromOnnx(static_cast<onnx::TensorProto_DataType>(onnx_const_value.data_type()));
    if (data_type == DataType_DT_UNDEFINED) {
      //MS_LOGE("not support onnx type %d", static_cast<onnx::TensorProto_DataType>(onnx_const_value.data_type()));
      return RET_ERROR;
    }
    std::unique_ptr<TensorDefT> tensor(new (std::nothrow) TensorDefT);
    if (tensor == nullptr) {
      //MS_LOGE("new tensor failed");
      return RET_ERROR;
    }
    tensor->dataType = data_type;
    tensor->format = Format_NCHW;
    for (const auto &it : dims) {
      tensor->dims.emplace_back(it);
    }
    tensor->refCount = MSCONST_WEIGHT_REFCOUNT;
    if (CopyOnnxTensorData(onnx_const_value, tensor.get())) {
      return RET_ERROR;
    }
    const auto index = tensor_cache->AddTensor(onnx_const_value.name(), tensor.release(), GRAPH_INPUT);
    //MS_LOGD("add const tensor: %s, index %d", onnx_const_value.name().c_str(), index)
  }
  return RET_OK;
}

STATUS OnnxModelParser::AddTensorCache(const onnx::ValueInfoProto &proto, TensorDefT *tensor) {
  auto data_type = GetDateTypeFromOnnx(static_cast<onnx::TensorProto_DataType>(proto.type().tensor_type().elem_type()));
  if (data_type == DataType_DT_UNDEFINED) {
    //MS_LOGE("not support onnx type %d",
            static_cast<onnx::TensorProto_DataType>(proto.type().tensor_type().elem_type()));
    return RET_ERROR;
  }
  tensor->dataType = data_type;
  tensor->dims = GetDimsFromOnnxValue(proto);
  tensor->format = Format_NCHW;
  tensor->refCount = MSCONST_WEIGHT_REFCOUNT;
  return RET_OK;
}

STATUS OnnxModelParser::SetGraphInputTensor(const onnx::GraphProto &onnx_graph, SubGraphDefT *sub_graph,
                                            TensorCache *tensor_cache) {
  for (const auto &input_value : onnx_graph.input()) {
    auto ret = tensor_cache->FindTensor(input_value.name());
    if (ret < 0) {
      std::unique_ptr<TensorDefT> tensor(new TensorDefT);
      if (AddTensorCache(input_value, tensor.get())) {
        return RET_ERROR;
      }
      auto tensor_index = tensor_cache->AddTensor(input_value.name(), tensor.release(), GRAPH_INPUT);
      sub_graph->inputIndex.emplace_back(static_cast<uint32_t>(tensor_index));
      //MS_LOGD("input_value name: %s, graph input index: %d", input_value.name().c_str(), tensor_index);
    }
  }
  return RET_OK;
}

STATUS OnnxModelParser::SetGraphOutputTensor(const onnx::GraphProto &onnx_graph, SubGraphDefT *sub_graph,
                                             TensorCache *tensor_cache) {
  for (const auto &output_value : onnx_graph.output()) {
    std::unique_ptr<TensorDefT> tensor(new TensorDefT);
    if (AddTensorCache(output_value, tensor.get())) {
      return RET_ERROR;
    }
    auto tensor_index = tensor_cache->AddTensor(output_value.name(), tensor.release(), OP_OUTPUT);
    sub_graph->outputIndex.emplace_back(tensor_index);
    //MS_LOGD("output_value name: %s, graph output index: %d", output_value.name().c_str(), tensor_index);
  }
  return RET_OK;
}

void OnnxModelParser::ParseOnnxGemmNode(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node,
                                        SubGraphDefT *sub_graph, TensorCache *tensor_cache) {
  std::unique_ptr<OpDefT> dst_op_1(new OpDefT);
  dst_op_1->name = "Gemm_MatMul_" + onnx_node.output(0);
  dst_op_1->fmkType = FmkType_ONNX;
  ParseOnnxNodeAttr(onnx_graph, onnx_node, "MatMul", dst_op_1.get());
  auto matmul_output_id = "Gemm_MatMul_" + onnx_node.output(0);
  std::vector<string> matmul_inputs{onnx_node.input(0), onnx_node.input(1)};
  std::vector<string> matmul_outputs{matmul_output_id};
  SetOpInputIndex(matmul_inputs, dst_op_1.get(), onnx_node, tensor_cache);
  SetOpOutputIndex(matmul_outputs, dst_op_1.get(), tensor_cache);
  sub_graph->nodes.emplace_back(std::move(dst_op_1));

  std::unique_ptr<OpDefT> dst_op_2(new OpDefT);
  dst_op_2->name = "Gemm_BiasAdd_" + onnx_node.output(0);
  dst_op_2->fmkType = FmkType_ONNX;
  ParseOnnxNodeAttr(onnx_graph, onnx_node, "BiasAdd", dst_op_2.get());
  std::vector<string> biasadd_inputs{matmul_output_id, onnx_node.input(2)};
  std::vector<string> biasadd_outputs{onnx_node.output(0)};
  SetOpInputIndex(biasadd_inputs, dst_op_2.get(), onnx_node, tensor_cache);
  SetOpOutputIndex(biasadd_outputs, dst_op_2.get(), tensor_cache);
  sub_graph->nodes.emplace_back(std::move(dst_op_2));
}

STATUS OnnxModelParser::ParseOnnxGivenFillNode(const onnx::NodeProto &onnx_node, TensorCache *tensor_cache) {
  // convert GivenTensorFill node to a weight/bias tensor
  auto ret = tensor_cache->FindTensor(onnx_node.output(0));
  if (ret < 0) {
    std::unique_ptr<TensorDefT> tensor(new TensorDefT);
    std::vector<int> shape;
    auto iter = std::find_if(onnx_node.attribute().begin(), onnx_node.attribute().end(),
                             [](const onnx::AttributeProto &attr) { return attr.name() == "shape"; });
    if (iter != onnx_node.attribute().end()) {
      (void)shape.insert(shape.begin(), iter->ints().begin(), iter->ints().end());
      std::for_each(shape.begin(), shape.end(), [](int sh) { //MS_LOGD("shape: %d", sh); });
    }
    tensor->dims = shape;
    tensor->format = Format_NUM_OF_FORMAT;
    tensor->refCount = MSCONST_WEIGHT_REFCOUNT;
    iter = std::find_if(onnx_node.attribute().begin(), onnx_node.attribute().end(),
                        [](const onnx::AttributeProto &attr) { return attr.name() == "values"; });
    // copy GivenIntTensorFill node value to tensor
    if (iter != onnx_node.attribute().end()) {
      size_t data_count = 1;
      std::for_each(shape.begin(), shape.end(), [&data_count](int dim) { data_count *= dim; });
      size_t data_size = 0;
      if (onnx_node.op_type() == "Int8GivenIntTensorFill") {
        // todo  how to read onnx-ori-dataType
        tensor->dataType = DataType_DT_INT32;
        data_size = data_count * sizeof(int32_t) / sizeof(uint8_t);
        tensor->data.resize(data_size);
        void *tensorData = tensor->data.data();
        auto castedTensorData = static_cast<int32_t *>(tensorData);
        MS_ASSERT(castedTensorData != nullptr);
        for (size_t i = 0; i < data_count; i++) {
          castedTensorData[i] = int32_t(iter->ints().data()[i]);
        }
      } else if (onnx_node.op_type() == "Int8GivenTensorFill") {
        // todo  how to read onnx-ori-dataType
        tensor->dataType = DataType_DT_UINT8;
        // todo: add * sizof(string)
        data_size = data_count;
        tensor->data.resize(data_size);
        //MS_LOGD("tensor data size %lu, s: %lu", data_size, sizeof(iter->s().data()));
        if (memcpy_s(tensor->data.data(), data_size, iter->s().data(), data_size) != 0) {
          //MS_LOGE("memcpy_s failed")
          return RET_ERROR;
        }
      } else {
        //MS_LOGE("unsupported data type %d", tensor->dataType);
        return RET_ERROR;
      }
    }
    auto index = tensor_cache->AddTensor(onnx_node.output(0), tensor.release(), GRAPH_INPUT);
    //MS_LOGD("add given tensor: %d", index);
  }
  return RET_OK;
}

STATUS OnnxModelParser::ParseOnnxNodeToDstOp(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node,
                                             OpDefT *dst_op, TensorCache *tensor_cache) {
  // change op_type() to name(), that is unique
  dst_op->name = onnx_node.op_type() + "_" + onnx_node.output(0);
  dst_op->fmkType = FmkType_ONNX;
  //MS_LOGD("onnx op name %s, dst op name: %s, input size %d", onnx_node.op_type().c_str(), dst_op->name.c_str(),
          onnx_node.input_size());
  // get the real op type
  SetOpQuantParams(onnx_graph, onnx_node, dst_op, tensor_cache);
  auto status = ParseOnnxNodeAttr(onnx_graph, onnx_node, onnx_node.op_type(), dst_op);
  if (status != RET_OK) {
    //MS_LOGE("parser onnx node attr failed");
    return status;
  }
  // set op input index
  std::vector<string> node_inputs;
  (void)node_inputs.insert(node_inputs.begin(), onnx_node.input().begin(), onnx_node.input().end());
  if (SetOpInputIndex(node_inputs, dst_op, onnx_node, tensor_cache)) {
    //MS_LOGE("SetOpInputIndex failed");
    return RET_ERROR;
  }
  // set op output index
  std::vector<string> node_outputs;
  (void)node_outputs.insert(node_outputs.begin(), onnx_node.output().begin(), onnx_node.output().end());
  if (SetOpOutputIndex(node_outputs, dst_op, tensor_cache) != RET_OK) {
    //MS_LOGE("SetOpOutputIndex failed");
    return RET_ERROR;
  }
  return RET_OK;
}

void OnnxModelParser::SetOpQuantParams(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node,
                                       mindspore::predict::OpDefT *dst_op, TensorCache *tensor_cache) {
  MS_ASSERT(dst_op != nullptr);
  MS_ASSERT(tensor_cache != nullptr);
  std::vector<string> quant_node_name;
  quant_node_name.insert(quant_node_name.begin(), onnx_node.input().begin(), onnx_node.input().end());
  quant_node_name.insert(quant_node_name.end(), onnx_node.output().begin(), onnx_node.output().end());
  std::vector<onnx::NodeProto> quant_node;
  for (const auto &str : quant_node_name) {
    for (auto &node : onnx_graph.node()) {
      if (node.output(0) == str) {
        quant_node.emplace_back(node);
        break;
      }
    }
  }
  auto needQuantParams = size_t(onnx_node.input().size() + onnx_node.output().size());
  for (auto iter = onnx_node.input().begin(); iter != onnx_node.input().end(); iter++) {
    if (IsContain(this->graphInputNames, *iter)) {
      needQuantParams--;
    }
  }
  size_t findQuantParams = 0;
  for (const auto &node : quant_node) {
    std::unique_ptr<mindspore::predict::QuantParamT> quant_param(new (std::nothrow) QuantParamT());
    if (quant_param == nullptr) {
      //MS_LOGE("new QuantParamT failed, node: %s", dst_op->name.c_str());
      return;
    }
    std::unique_ptr<mindspore::predict::QuantParamArrayT> quant_param_array(new (std::nothrow) QuantParamArrayT());
    if (quant_param == nullptr) {
      //MS_LOGE("new QuantParamArrayT failed, node: %s", dst_op->name.c_str());
      return;
    }
    int argNum = 0;
    for (const auto &onnx_node_attr : node.attribute()) {
      if (onnx_node_attr.name() == "Y_scale") {
        quant_param->scale = onnx_node_attr.f();
        argNum++;
      } else if (onnx_node_attr.name() == "Y_zero_point") {
        quant_param->zeroPoint = static_cast<int32_t>(onnx_node_attr.i());
        argNum++;
      }
    }
    if (argNum != 2) {
      quant_param->scale = FLT_MAX;
      quant_param->zeroPoint = 0;
      quant_param->min = FLT_MAX;
      quant_param->max = FLT_MAX;
    }
    quant_param_array->param.emplace_back(std::move(quant_param));
    dst_op->quantParam.emplace_back(std::move(quant_param_array));
    if (argNum == 2) {
      findQuantParams++;
    }
  }
  if (findQuantParams == needQuantParams) {
    dst_op->quantType = QuantType_AwareTrainning;
  } else {
    dst_op->quantType = QuantType_QUANT_NONE;
  }
}

STATUS OnnxModelParser::ParseOnnxNodeAttr(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node,
                                          const string &onnx_op_type, mindspore::predict::OpDefT *dst_op) {
  auto node_parser = OnnxNodeParserRegistry::GetInstance()->GetNodeParser(onnx_op_type);
  if (node_parser == nullptr) {
    //MS_LOGE("not find %s, node parser is nullptr", onnx_op_type.c_str());
    return RET_NULL_PTR;
  }
  return node_parser->Parse(onnx_graph, onnx_node, dst_op);
}

STATUS OnnxModelParser::SetOpInputIndex(const std::vector<string> &node_inputs, OpDefT *dst_op,
                                        const onnx::NodeProto &onnx_node, TensorCache *tensor_cache) {
  Format format = Format_MAX;
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    if (onnx_node_attr.name() == "order") {
      if (onnx_node_attr.s() == "NHWC") {
        format = Format_NHWC;
      } else {
        //MS_LOGE("Unsupported format: %s", onnx_node_attr.s().c_str());
        return RET_ERROR;
      }
    }
  }
  for (const auto &onnx_node_input : node_inputs) {
    auto index = tensor_cache->FindTensor(onnx_node_input);
    if (index < 0) {
      std::unique_ptr<TensorDefT> tensor(new TensorDefT);
      index = tensor_cache->AddTensor(onnx_node_input, tensor.release(), OP_OUTPUT);
    }
    if (format != Format_MAX) {
      auto inTensor = tensor_cache->GetCachedTensor().at(index);
      inTensor->format = format;
    }
    //MS_LOGD("node: %s, input index: %d", onnx_node_input.c_str(), index);
    dst_op->inputIndex.emplace_back(index);
  }
  return RET_OK;
}

STATUS OnnxModelParser::SetOpOutputIndex(const std::vector<string> &node_outputs, OpDefT *dst_op,
                                         TensorCache *tensor_cache) {
  for (const auto &onnx_node_output : node_outputs) {
    auto index = tensor_cache->FindTensor(onnx_node_output);
    if (index < 0) {
      std::unique_ptr<TensorDefT> tensor(new TensorDefT);
      index = tensor_cache->AddTensor(onnx_node_output, tensor.release(), OP_OUTPUT);
    }
    //MS_LOGD("node: %s, input index: %d", onnx_node_output.c_str(), index);
    dst_op->outputIndex.emplace_back(index);
  }
  return RET_OK;
}

STATUS OnnxModelParser::CopyOnnxTensorData(const onnx::TensorProto &onnx_const_value,
                                           mindspore::predict::TensorDefT *tensor) {
  size_t data_count = 1;
  std::for_each(tensor->dims.begin(), tensor->dims.end(), [&data_count](int dim) { data_count *= dim; });
  size_t data_size = 0;
  const void *tensor_data = nullptr;
  switch (tensor->dataType) {
    case DataType_DT_FLOAT:
      data_size = data_count * sizeof(float);
      if (onnx_const_value.float_data_size() == 0) {
        tensor_data = onnx_const_value.raw_data().data();
      } else {
        tensor_data = onnx_const_value.float_data().data();
      }
      break;
    case DataType_DT_INT32:
      data_size = data_count * sizeof(int);
      if (onnx_const_value.int32_data_size() == 0) {
        tensor_data = onnx_const_value.raw_data().data();
      } else {
        tensor_data = onnx_const_value.int32_data().data();
      }
      break;
    case DataType_DT_INT64:
      data_size = data_count * sizeof(int64_t);
      if (onnx_const_value.int64_data_size() == 0) {
        tensor_data = onnx_const_value.raw_data().data();
      } else {
        tensor_data = onnx_const_value.int64_data().data();
      }
      break;
    case DataType_DT_UINT8:
    case DataType_DT_INT8:
      data_size = data_count * sizeof(uint8_t);
      tensor_data = onnx_const_value.raw_data().data();
      break;
    default:
      //MS_LOGE("unsupported data type %d", tensor->dataType);
      return RET_ERROR;
  }
  tensor->data.resize(data_size);
  if (memcpy_s(static_cast<void *>(tensor->data.data()), data_size, tensor_data, data_size) != 0) {
    //MS_LOGE("memcpy_s failed")
    return RET_ERROR;
  }
  return RET_OK;
}

STATUS OnnxModelParser::SetAllTensors(const TensorCache &tensor_cache, SubGraphDefT *sub_graphDef) {
  std::vector<TensorDefT *> tensors = tensor_cache.GetCachedTensor();
  for (auto iter : tensors) {
    std::unique_ptr<TensorDefT> temp(iter);
    sub_graphDef->allTensors.emplace_back(move(temp));
  }
  return RET_OK;
}

void OnnxModelParser::FindGraphInputAndConst(const onnx::GraphProto &onnx_graph) {
  this->graphInputNames.clear();
  this->graphConstNames.clear();
  for (auto &onnx_const : onnx_graph.initializer()) {
    this->graphConstNames.emplace_back(onnx_const.name());
  }
  for (auto &onnx_input : onnx_graph.input()) {
    if (!IsContain(this->graphConstNames, onnx_input.name())) {
      this->graphInputNames.emplace_back(onnx_input.name());
    }
  }
}

GraphDefT *OnnxModelParser::Parse(const std::string &modelFile, const std::string &weightFile) {
  if (ValidateFileStr(modelFile, ".onnx") != RET_OK) {
    //MS_LOGE("Input illegal: modelFile must be *.onnx");
    return nullptr;
  }
  std::unique_ptr<GraphDefT> dst_graph(new GraphDefT());
  onnx::ModelProto onnx_model;
  if (ReadOnnxModelFromBinary(modelFile, &onnx_model) != RET_OK) {
    //MS_LOGE("read onnx model fail");
    return nullptr;
  }
  const onnx::GraphProto &onnx_graph = onnx_model.graph();
  //MS_LOGI("model producer name: %s, graph name: %s", onnx_model.producer_name().c_str(), onnx_graph.name().c_str());
  TensorCache tensor_cache;
  std::unique_ptr<SubGraphDefT> sub_graph(new SubGraphDefT);
  sub_graph->name = onnx_graph.name();
  // find out input names and const names
  FindGraphInputAndConst(onnx_graph);
  // set const tensor
  if (SetGraphConstTensor(onnx_graph, &tensor_cache)) {
    //MS_LOGE("SetGraphConstTensor failed");
    return nullptr;
  }
  // init onnx model graph input tensor
  if (SetGraphInputTensor(onnx_graph, sub_graph.get(), &tensor_cache)) {
    //MS_LOGE("SetGraphInputTensor failed");
    return nullptr;
  }
  // init onnx model graph output tensor
  if (SetGraphOutputTensor(onnx_graph, sub_graph.get(), &tensor_cache)) {
    //MS_LOGE("SetGraphOutputTensor failed");
    return nullptr;
  }
  // init op node input/output tensor, and dst_op attr
  for (const auto &onnx_node : onnx_graph.node()) {
    if (onnx_node.op_type() == "Gemm") {
      ParseOnnxGemmNode(onnx_graph, onnx_node, sub_graph.get(), &tensor_cache);
      continue;
    } else if (onnx_node.op_type() == "Int8GivenIntTensorFill" || onnx_node.op_type() == "Int8GivenTensorFill") {
      auto status = ParseOnnxGivenFillNode(onnx_node, &tensor_cache);
      if (status != RET_OK) {
        //MS_LOGE("ParseOnnxGivenFillNode failed: %d", status);
        return nullptr;
      }
      continue;
    }

    std::unique_ptr<OpDefT> dst_op(new OpDefT);
    if (ParseOnnxNodeToDstOp(onnx_graph, onnx_node, dst_op.get(), &tensor_cache)) {
      //MS_LOGE("parse node %s failed", onnx_node.op_type().c_str())
      return nullptr;
    }
    sub_graph->nodes.emplace_back(std::move(dst_op));
  }
  SetAllTensors(tensor_cache, sub_graph.get());
  sub_graph->mempoolSize = 0;
  sub_graph->name = GetModelName(modelFile);
  dst_graph->subgraphs.emplace_back(std::move(sub_graph));
  return dst_graph.release();
}
}  // namespace lite
}  // namespace mindspore
