/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "tools/converter/parser/onnx/onnx_conv2d_add_parser.h"
#include <string>
#include <memory>
#include <utility>
#include <vector>
#include "ops/custom.h"
#include "nnacl/op_base.h"

namespace mindspore::lite {

PrimitiveCPtr OnnxConv2dAddParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::Custom>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  std::vector<std::string> input_name = {"input", "weight", "bias", "addInput"};
  std::vector<std::string> output_name = {"addInput"};
  prim->AddAttr(kAttrInputNames, api::MakeValue(input_name));
  prim->AddAttr(kAttrOutputNames, api::MakeValue(output_name));
  prim->set_type("Conv2dAdd");
  prim->AddAttr("reg_op_name", api::MakeValue("Conv2dAdd"));

  std::vector<int64_t> strides = {1, 1};
  std::vector<int64_t> pads = {1, 1, 1, 1};
  std::vector<int64_t> dilations = {1, 1};
  prim->AddAttr(kAttrStrides, api::MakeValue(strides));
  prim->AddAttr(kAttrPads, api::MakeValue(pads));
  prim->AddAttr(kAttrDilations, api::MakeValue(dilations));

  return prim->GetPrim();
}

OnnxNodeRegistrar g_onnxConv2dAddParser("Conv2dAdd", new OnnxConv2dAddParser());
}  // namespace mindspore::lite
