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

  //  primitive_c->set_begin_mask()?
  //  primitive_c->set_end_mask()?
  //  primitive_c->set_ellipsis_mask()?
  //  primitive_c->set_new_axis_mask()?
  //  primitive_c->set_shrink_axis_mask()?;

  return primitive_c;
}

OnnxNodeRegistrar g_onnxSliceParser("Slice", new OnnxSliceParser());
}  // namespace lite
}  // namespace mindspore
