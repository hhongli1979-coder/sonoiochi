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

#include "tools/converter/parser/onnx/onnx_quantize_parser.h"
#include <memory>
#include "c_ops/quantd_type_cast.h"

namespace mindspore {
namespace lite {
lite::PrimitiveC *OnnxQuantizeParser::ParseLitePrimitive(const onnx::GraphProto &onnx_graph,
                                                         const onnx::NodeProto &onnx_node) {
  MS_LOG(DEBUG) << "onnx QuantizeDequantizeParser";
  auto attr = std::make_unique<schema::QuantDTypeCastT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed.";
    return nullptr;
  }
  if (onnx_node.op_type() == "Int8Quantize") {
    attr->srcT = kNumberTypeFloat32;
    attr->dstT = kNumberTypeUInt8;
  } else if (onnx_node.op_type() == "Int8Dequantize") {
    attr->srcT = kNumberTypeUInt8;
    attr->dstT = kNumberTypeFloat32;
  } else {
    MS_LOG(ERROR) << "Unsupported nodeType: " << onnx_node.op_type().c_str();
    return nullptr;
  }
  auto primitive = std::make_unique<schema::PrimitiveT>();
  if (primitive == nullptr) {
    MS_LOG(ERROR) << "new primitive failed";
    return nullptr;
  }
  primitive->value.type = schema::PrimitiveType_QuantDTypeCast;
  primitive->value.value = attr.release();
  return PrimitiveC::Create(primitive.release());
}

mindspore::PrimitiveC *OnnxQuantizeParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto primitive_c = new (std::nothrow) mindspore::QuantDTypeCast;
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new QuantDTypeCast failed";
    return nullptr;
  }

  if (onnx_node.op_type() == "Int8Quantize") {
    primitive_c->set_src_t(kNumberTypeFloat32);
    primitive_c->set_dst_t(kNumberTypeUInt8);
  } else if (onnx_node.op_type() == "Int8Dequantize") {
    primitive_c->set_src_t(kNumberTypeUInt8);
    primitive_c->set_dst_t(kNumberTypeFloat32);
  } else {
    MS_LOG(ERROR) << "Unsupported nodeType: " << onnx_node.op_type().c_str();
    return nullptr;
  }

  return primitive_c;
}

OnnxNodeRegistrar g_onnxInt8QuantizeParser("Int8Quantize", new OnnxQuantizeParser());
OnnxNodeRegistrar g_onnxInt8DequantizeParser("Int8Dequantize", new OnnxQuantizeParser());
}  // namespace lite
}  // namespace mindspore
