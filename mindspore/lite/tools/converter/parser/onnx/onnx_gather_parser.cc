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

#include "tools/converter/parser/onnx/onnx_gather_parser.h"
#include <memory>
#include "infer/ops_func_impl/gather.h"
#include "op_def/auto_generate/gen_lite_ops.h"
#include "nnacl/op_base.h"

namespace mindspore {
namespace lite {
PrimitiveCPtr OnnxGatherParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::Gather>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  auto prim_c = prim->GetPrim();
  MS_CHECK_TRUE_RET(prim_c != nullptr, nullptr);
  int64_t axis = 0;
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    const auto &attribute_name = onnx_node_attr.name();
    if (attribute_name == "axis") {
      axis = static_cast<int64_t>(onnx_node_attr.i());
    }
  }
  (void)prim_c->AddAttr("axis", MakeValue(axis));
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

  return prim->GetPrim();
}

OnnxNodeRegistrar g_onnxGatherParser("Gather", new OnnxGatherParser());
}  // namespace lite
}  // namespace mindspore
