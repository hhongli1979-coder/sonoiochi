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

#include "tools/converter/parser/onnx/onnx_unsqueeze_parser.h"
#include <memory>
#include <vector>
#include "infer/unsqueeze.h"
#include "nnacl/op_base.h"

namespace mindspore {
namespace lite {
PrimitiveCPtr OnnxUnSqueezeParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::Unsqueeze>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  std::vector<int64_t> axis;
  if (onnx_node.input_size() == 1) {
    for (const auto &onnx_node_attr : onnx_node.attribute()) {
      const auto &attribute_name = onnx_node_attr.name();
      if (attribute_name == "axes") {
        for (int i = 0; i < onnx_node_attr.ints().size(); ++i) {
          axis.emplace_back(onnx_node_attr.ints(i));
        }
      }
    }
  } else {
    MS_CHECK_GE(onnx_node.input_size(), kInputSize1, nullptr);
    const auto &input_name = onnx_node.input(1);
    auto slope_data = OnnxNodeParser::GetConstantTensorData(onnx_graph, input_name);
    if (slope_data == nullptr) {
      MS_LOG(ERROR) << "Failed to find const axis input, input name " << input_name << ", current node "
                    << onnx_node.name();
      return nullptr;
    }
    const int64_t *slope_int64_data;
    int64_t slope_size = 0;
    if (slope_data->raw_data().size() > 0) {
      slope_int64_data = reinterpret_cast<const int64_t *>(slope_data->raw_data().data());
      MS_CHECK_TRUE_RET(slope_int64_data != nullptr, nullptr);
      slope_size = static_cast<int64_t>(slope_data->raw_data().size() / sizeof(int64_t));
    } else if (slope_data->int64_data().size() > 0) {
      slope_int64_data = slope_data->int64_data().data();
      MS_CHECK_TRUE_RET(slope_int64_data != nullptr, nullptr);
      slope_size = slope_data->int64_data().size();
    } else {
      MS_LOG(ERROR) << "Data size is 0!";
      return nullptr;
    }
    axis.resize(slope_size);
    if (INT_MUL_OVERFLOW_THRESHOLD(static_cast<size_t>(slope_size), sizeof(int64_t), SIZE_MAX)) {
      MS_LOG(ERROR) << "data_size overflow!";
      return nullptr;
    }
    if (memcpy_s(axis.data(), slope_size * sizeof(int64_t), slope_int64_data, slope_size * sizeof(int64_t)) != EOK) {
      MS_LOG(ERROR) << "memcpy_s failed!";
      return nullptr;
    }
  }
  prim->set_axis(axis);
  auto prim_c = prim->GetPrim();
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

OnnxNodeRegistrar g_onnxUnsqueezeParser("Unsqueeze", new OnnxUnSqueezeParser());
}  // namespace lite
}  // namespace mindspore
