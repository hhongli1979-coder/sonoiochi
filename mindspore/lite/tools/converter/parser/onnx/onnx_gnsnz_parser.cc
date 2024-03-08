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

#include "tools/converter/parser/onnx/onnx_gnsnz_parser.h"
#include <memory>
#include <string>
#include <vector>
#include "ops/custom.h"

namespace mindspore {
namespace lite {
PrimitiveCPtr OnnxGNSNZParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto prim = std::make_unique<ops::Custom>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  std::vector<std::string> input_name = {"x", "beta", "gamma"};
  std::vector<std::string> output_name = {"z"};
  prim->AddAttr("input_names", api::MakeValue(input_name));
  prim->AddAttr("output_names", api::MakeValue(output_name));
  prim->set_type("GNSNZ");
  prim->AddAttr("reg_op_name", api::MakeValue("GNSNZ"));
  prim->AddAttr("num_groups", api::MakeValue(32));
  prim->AddAttr("eps", api::MakeValue(0.00001));
  return prim->GetPrim();
}

OnnxNodeRegistrar g_onnxGNSNZParser("GNSNZ", new OnnxGNSNZParser());
}  // namespace lite
}  // namespace mindspore
