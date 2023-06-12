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

#include "tools/converter/parser/onnx/onnx_split_parser.h"
#include <memory>
#include <vector>
#include <algorithm>
#include "ops/split.h"
#include "nnacl/op_base.h"

namespace mindspore {
namespace lite {
namespace {
constexpr int max_supported_opset_version = 18;
}

PrimitiveCPtr OnnxSplitParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto opset_version = OnnxNodeParser::opset_version();
  if (opset_version >= max_supported_opset_version) {
    MS_LOG(ERROR) << "unsupported split for opset version >=18, current version is " << opset_version;
  }
  auto prim = std::make_unique<ops::Split>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    const auto &attribute_name = onnx_node_attr.name();
    if (attribute_name == kAttrAxis || attribute_name == kAttrSplitDim) {
      prim->set_axis(onnx_node_attr.i());
    } else if (attribute_name == kAttrSplit) {
      std::vector<int64_t> size_splits;
      size_splits.resize(onnx_node_attr.ints_size());
      std::copy(onnx_node_attr.ints().begin(), onnx_node_attr.ints().end(), size_splits.begin());
      prim->set_size_splits(size_splits);
      prim->set_output_num(onnx_node_attr.ints_size());
    }
  }
  return prim->GetPrim();
}

OnnxNodeRegistrar g_onnxSplitParser("Split", new OnnxSplitParser());
}  // namespace lite
}  // namespace mindspore
