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

#include "tools/converter/parser/onnx/onnx_slice_parser.h"
#include <functional>
#include <memory>
#include <numeric>
#include <vector>
#include <string>
#include "c_ops/strided_slice.h"

namespace mindspore {
namespace lite {
mindspore::PrimitiveC *OnnxSliceParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  auto primitive_c = new (std::nothrow) mindspore::StridedSlice;
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new StridedSlice failed";
    return nullptr;
  }

  std::vector<int32_t> starts;
  std::vector<int32_t> ends;
  std::vector<int32_t> axes;
  std::vector<int32_t> steps;
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    const auto &attribute_name = onnx_node_attr.name();
    if (attribute_name == "starts") {
      const int num = onnx_node_attr.ints_size();
      starts.clear();
      for (int i = 0; i < num; ++i) {
        starts.push_back(onnx_node_attr.ints()[i]);
      }
      primitive_c->AddAttr("starts", MakeValue(starts));
    } else if (attribute_name == "axes") {
      const int num = onnx_node_attr.ints_size();
      axes.clear();
      for (int i = 0; i < num; ++i) {
        axes.push_back(onnx_node_attr.ints()[i]);
      }
      primitive_c->AddAttr("axes", MakeValue(axes));
    } else if (attribute_name == "ends") {
      const int num = onnx_node_attr.ints_size();
      ends.clear();
      for (int i = 0; i < num; ++i) {
        ends.push_back(onnx_node_attr.ints()[i]);
      }
      primitive_c->AddAttr("ends", MakeValue(ends));
    } else if (attribute_name == "steps") {
      const int num = onnx_node_attr.ints_size();
      steps.clear();
      for (int i = 0; i < num; ++i) {
        steps.push_back(onnx_node_attr.ints()[i]);
      }
      primitive_c->AddAttr("steps", MakeValue(steps));
    }
  }

  return primitive_c;
}

OnnxNodeRegistrar g_onnxSliceParser("Slice", new OnnxSliceParser());
}  // namespace lite
}  // namespace mindspore
