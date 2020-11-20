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

#ifndef MINDSPORE_CCSRC_UTILS_LOAD_ONNX_ANF_MODEL_PARSER_H
#define MINDSPORE_CCSRC_UTILS_LOAD_ONNX_ANF_MODEL_PARSER_H

#include <string>
#include <map>
#include <unordered_map>
#include "google/protobuf/io/zero_copy_stream_impl.h"
#include "ir/func_graph.h"
#include "proto/onnx.pb.h"

namespace mindspore {
namespace lite {
using int32 = int32_t;
using int64 = int64_t;
using uint64 = uint64_t;
class MSONNXModelProtoParser {
 public:
  MSONNXModelProtoParser() : producer_name_(""), producer_version_(""), model_version_(0), ir_version_(0) ,opset_import_version_(0) {}
  ~MSONNXModelProtoParser() = default;

  FuncGraphPtr OnnxParse(const onnx::ModelProto &model_proto);
  bool MSONNXParseModelConfigureInfo(const onnx::ModelProto &model_proto);

  std::string GetProducerName() { return producer_name_; }
  int GetProducerVersion() { return model_version_; }
  int GetIrVersion() { return ir_version_; }

 private:
  bool OnnxBuildFuncGraph(const FuncGraphPtr &outputFuncGraph, const onnx::GraphProto &importProto);
  bool OnnxImportParametersForGraph(const FuncGraphPtr &outputFuncGraph, const onnx::GraphProto &importProto);
  bool OnnxImportNodesForGraph(const FuncGraphPtr &outputFuncGraph, const onnx::GraphProto &importProto);

  bool OnnxBuildInitializerForFunGraph(const ParameterPtr &node, const onnx::TensorProto &tensor_proto);
  bool OnnxBuildParameterForFuncGraph(const ParameterPtr &node, const onnx::ValueInfoProto &value_proto);

  bool OnnxBuildValueNodeForFuncGraph(const onnx::NodeProto &node_proto);
  CNodePtr OnnxBuildCNodeForFuncGraph(const FuncGraphPtr &outputFuncGraph, const onnx::NodeProto &node_proto);
  bool OnnxBuildReturnForFuncGraph(const FuncGraphPtr &outputFuncGraph, const onnx::GraphProto &importProto,
                                   const CNodePtr &cnode_ptr);

  bool OnnxGetAttrValueForValueNode(const std::string &value_node_name, const onnx::AttributeProto &attr_proto);
  bool OnnxObtainValueNodeInScalarForm(const std::string &value_node_name, const onnx::TensorProto &attr_tensor);
  bool OnnxObtainValueNodeWithRawData(const std::string &value_node_name, const onnx::TensorProto &attr_tensor);

  bool OnnxGetAttrValueForConvCNode(const PrimitivePtr &prim, const onnx::NodeProto &node_proto);
  bool OnnxGetAttrValueForMaxPoolCNode(const PrimitivePtr &prim, const onnx::NodeProto &node_proto);
  bool OnnxGetAttrValueForMatMulCNode(const PrimitivePtr &prim, const onnx::NodeProto &node_proto);

  // ValuePtr MSONNXModelProtoParser::OnnxObtainCNodeAttrInScalarForm(const onnx::TensorProto &attr_tensor, int i);


  std::string producer_name_;
  std::string producer_version_;
  int model_version_;
  int ir_version_;
  int opset_import_version_;

  std::unordered_map<std::string, AnfNodePtr> onnx_anfnode_build_map_;
  std::map<std::string, onnx::TensorProto> onnx_default_para_map_;
};
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_UTILS_LOAD_ONNX_ANF_MODEL_PARSER_H
