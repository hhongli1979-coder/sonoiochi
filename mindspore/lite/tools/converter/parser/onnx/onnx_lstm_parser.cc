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

#include "tools/converter/parser/onnx/onnx_lstm_parser.h"
#include <memory>
#include "c_ops/lstm.h"

namespace mindspore {
namespace lite {
lite::PrimitiveC *OnnxLstmParser::ParseLitePrimitive(const onnx::GraphProto &onnx_graph,
                                                     const onnx::NodeProto &onnx_node) {
  MS_LOG(DEBUG) << "onnx LstmParser";
  auto attr = std::make_unique<schema::LSTMT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return nullptr;
  }

  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    if (onnx_node_attr.name() == "direction") {
      const auto &direction = onnx_node_attr.s();
      attr->bidirectional = direction == "bidirectional";
    }
  }

  auto primitive = std::make_unique<schema::PrimitiveT>();
  if (primitive == nullptr) {
    MS_LOG(ERROR) << "new primitive failed";
    return nullptr;
  }
  primitive->value.type = schema::PrimitiveType_LSTM;
  primitive->value.value = attr.release();
  return PrimitiveC::Create(primitive.release());
}

mindspore::PrimitiveC *OnnxLstmParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto primitive_c = new (std::nothrow) mindspore::LSTM;
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new LSTM failed";
    return nullptr;
  }
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    if (onnx_node_attr.name() == "direction") {
      const auto &direction = onnx_node_attr.s();
      bool bidirectional = direction == "bidirectional";
      primitive_c->set_bidirectional(bidirectional);
      if (bidirectional) {
        primitive_c->set_num_directions(2);
      } else {
        primitive_c->set_num_directions(1);
      }
    } else if (onnx_node_attr.name() == "hidden_size") {
      primitive_c->set_hidden_size(onnx_node_attr.i());
    } else if (onnx_node_attr.name() == "clip") {
      primitive_c->set_dropout(onnx_node_attr.f());
    } else if (onnx_node_attr.name() == "activations") {
      primitive_c->set_has_bias(true);
    }
  }

  return primitive_c;
}

OnnxNodeRegistrar g_onnxLstmParser("LSTM", new OnnxLstmParser());
}  // namespace lite
}  // namespace mindspore
