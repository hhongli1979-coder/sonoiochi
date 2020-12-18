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

#include "tools/converter/parser/onnx/onnx_instance_norm_parser.h"
#include <memory>
#include "c_ops/layer_norm.h"

namespace mindspore {
namespace lite {
lite::PrimitiveC *OnnxInstanceNormParser::ParseLitePrimitive(const onnx::GraphProto &onnx_graph,
                                                             const onnx::NodeProto &onnx_node) {
  MS_LOG(DEBUG) << "onnx InstanceNormParser";
  auto attr = std::make_unique<schema::LayerNormT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return nullptr;
  }

  if (!onnx_node.attribute().empty()) {
    auto onnx_node_attr = onnx_node.attribute().at(0);
    if (onnx_node_attr.name() == "epsilon") {
      attr->epsilon = onnx_node_attr.f();
    }
  }
  auto primitive = std::make_unique<schema::PrimitiveT>();
  if (primitive == nullptr) {
    MS_LOG(ERROR) << "new primitive failed";
    return nullptr;
  }
  attr->elementwiseAffine = true;
  primitive->value.type = schema::PrimitiveType_LayerNorm;
  primitive->value.value = attr.release();
  return PrimitiveC::Create(primitive.release());
}

mindspore::PrimitiveC *OnnxInstanceNormParser::Parse(const onnx::GraphProto &onnx_graph,
                                                     const onnx::NodeProto &onnx_node) {
  auto primitive_c = new (std::nothrow) mindspore::LayerNorm;
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new LayerNorm failed";
    return nullptr;
  }

  if (!onnx_node.attribute().empty()) {
    auto onnx_node_attr = onnx_node.attribute().at(0);
    if (onnx_node_attr.name() == "epsilon") {
      primitive_c->set_epsilon(onnx_node_attr.f());
    }
  }

  return primitive_c;
}

OnnxNodeRegistrar g_onnxInstanceNormParser("InstanceNormalization", new OnnxInstanceNormParser());
}  // namespace lite
}  // namespace mindspore
