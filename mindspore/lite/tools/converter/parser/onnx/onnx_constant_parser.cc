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

#include "tools/converter/parser/onnx/onnx_constant_parser.h"
#include <vector>
#include "tools/converter/parser/onnx/onnx_model_parser.h"
#include "c_ops/constant.h"

namespace mindspore {
namespace lite {

mindspore::PrimitiveC *OnnxConstantParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto primitive_c = new (std::nothrow) mindspore::Constant;
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new Constant failed";
    return nullptr;
  }

  return primitive_c;
}

OnnxNodeRegistrar g_onnxConstantParser("Constant", new OnnxConstantParser());
OnnxNodeRegistrar g_onnxInt8GivenIntTensorFillParser("Int8GivenIntTensorFill", new OnnxConstantParser());
OnnxNodeRegistrar g_onnxInt8GivenTensorFillParser("Int8GivenTensorFill", new OnnxConstantParser());
}  // namespace lite
}  // namespace mindspore
