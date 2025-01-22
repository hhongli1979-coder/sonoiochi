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

#include "tools/converter/parser/onnx/onnx_matmul_parser.h"
#include <memory>
#include "infer/cxx_api/mat_mul_fusion.h"
#include "nnacl/op_base.h"
#include "src/common/utils.h"
#include <sstream>
#include <iostream>

namespace mindspore {
namespace lite {
PrimitiveCPtr OnnxMatmulParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::MatMulFusion>();
  auto prim_c = prim->GetPrim();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  float alpha = 1.0f;
  float beta = 1.0f;
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    const auto &attribute_name = onnx_node_attr.name();
    if (attribute_name == "transA") {
      prim->set_transpose_a(static_cast<bool>(onnx_node_attr.i()));
    } else if (attribute_name == "transB") {
      prim->set_transpose_b(static_cast<bool>(onnx_node_attr.i()));
    } else if (attribute_name == "alpha") {
      alpha = onnx_node_attr.f();
    } else if (attribute_name == "beta") {
      beta = onnx_node_attr.f();
    }
  }
  MS_LOG(ERROR) << "onnx node name:" << onnx_node.name();
  MS_LOG(ERROR) << "ver 2";
  // std::vector<std::string> label_node_names;
  std::map<std::string, std::string> label_node_map;
  auto env_var = std::getenv("MULTISTREAM_NODE_LIST");
  MS_LOG(ERROR) << "env_var:" << env_var;
  if (env_var != nullptr) {
    std::string env_var_value(env_var);
    MS_LOG(ERROR) << "env_var value:" << env_var_value;
    std::stringstream ss(env_var_value);
    std::string token;
    while(std::getline(ss, token, ';')) {
      size_t pos = token.find(':');
      if (pos != std::string::npos) {
        std::string key = token.substr(0, pos);
        std::string value = token.substr(pos+1);
        label_node_map[key] = value;
      }
    }
  }
  for (auto it : label_node_map) {
    MS_LOG(ERROR) << "key:" << it.first << ", value:" << it.second;
  }
  auto it = label_node_map.find(onnx_node.name());
  if (it != label_node_map.end()) {
    MS_LOG(ERROR) << "add attr name stream label";
    prim_c->AddAttr("_stream_label", MakeValue<std::string>(it->second));
  }
  if (!FloatCompare(alpha, 1.0f) || (!FloatCompare(beta, 1.0f) && !(onnx_node.input().size() == 2 &&
                                                                    FloatCompare(beta)))) {  // 2 : input num is A and B
    MS_LOG(ERROR) << "not support alpha * A * B + beta * C";
    return nullptr;
  }
  prim->set_activation_type(mindspore::NO_ACTIVATION);
  return prim->GetPrim();
}

OnnxNodeRegistrar g_onnxMatmulParser("MatMul", new OnnxMatmulParser());
OnnxNodeRegistrar g_onnxGemmParser("Gemm", new OnnxMatmulParser());
}  // namespace lite
}  // namespace mindspore
