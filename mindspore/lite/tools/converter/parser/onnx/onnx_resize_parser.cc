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

#include "tools/converter/parser/onnx/onnx_resize_parser.h"
#include <string>
#include <vector>
#include "c_ops/resize_bilinear.h"

namespace mindspore {
namespace lite {
mindspore::PrimitiveC *OnnxResizeParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  bool align_corners = false;
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    const auto &attribute_name = onnx_node_attr.name();
    if (attribute_name == "mode") {
      if (onnx_node_attr.s() != "linear") {
        MS_LOG(ERROR) << "nearest and cubic methods are not supported now.";
        return nullptr;
      }
    }

    if (attribute_name == "coordinate_transformation_mode") {
      if (onnx_node_attr.s() == "align_corners") {
        align_corners = true;
      }
    }
  }

  // use bilinear method
  auto primitive_c = new (std::nothrow) mindspore::ResizeBilinear;
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new ResizeBilinear failed";
    return nullptr;
  }
  primitive_c->set_align_corners(align_corners);

  return primitive_c;
}

OnnxNodeRegistrar g_onnxResizeParser("Resize", new OnnxResizeParser());
OnnxNodeRegistrar g_onnxUpsampleParser("Upsample", new OnnxResizeParser());
}  // namespace lite
}  // namespace mindspore
