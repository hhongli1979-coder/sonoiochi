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

#include "tools/converter/parser/onnx/onnx_splice_parser.h"
#include <vector>
#include <string>
#include <memory>

namespace mindspore {
namespace lite {
lite::PrimitiveC *OnnxSpliceParser::ParseLitePrimitive(const onnx::GraphProto &onnx_graph,
                                                       const onnx::NodeProto &onnx_node) {
  MS_LOG(DEBUG) << "onnx Splice Parser";
  auto primitive = std::make_unique<schema::PrimitiveT>();
  auto attr = std::make_unique<schema::SpliceT>();
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    const std::string attribute_name = onnx_node_attr.name();
    if (attribute_name == "context") {
      const int32_t size = onnx_node_attr.ints_size();
      attr->context.resize(size);
      for (int32_t i = 0; i < size; i++) {
        attr->context[i] = static_cast<int32_t>(onnx_node_attr.ints(i));
      }
    } else if (attribute_name == "forward_indexes") {
      const int32_t size = onnx_node_attr.ints_size();
      attr->forward_indexes.resize(size);
      for (int32_t i = 0; i < size; i++) {
        attr->forward_indexes[i] = static_cast<int32_t>(onnx_node_attr.ints(i));
      }
    } else if (attribute_name == "output_dim") {
      attr->output_dim = static_cast<int32_t>(onnx_node_attr.i());
    } else {
      MS_LOG(ERROR) << "unsupported attribute in splice " << attribute_name;
      return nullptr;
    }
  }
  primitive->value.type = schema::PrimitiveType_Splice;
  primitive->value.value = attr.release();
  return PrimitiveC::Create(primitive.release());
}

OnnxNodeRegistrar g_onnxSpliceParser("Splice", new OnnxSpliceParser());
}  // namespace lite
}  // namespace mindspore
