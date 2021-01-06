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

#include "tools/converter/parser/tflite/tflite_resize_parser.h"
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "c_ops/resize_bilinear.h"

namespace mindspore {
namespace lite {
mindspore::PrimitiveC *TfliteResizeBilinearParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                         const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::ResizeBilinear();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new ResizeBilinear failed";
    return nullptr;
  }

  MS_ASSERT(tflite_op != nullptr);
  MS_ASSERT(tflite_model != nullptr);
  const auto &tflite_subgraph = tflite_model->subgraphs.front();
  if (tflite_subgraph == nullptr) {
    MS_LOG(ERROR) << "tflite_subgraph is nullptr";
    return nullptr;
  }
  const auto &tfliteAttr = tflite_op->builtin_options.AsResizeBilinearOptions();
  if (tfliteAttr == nullptr) {
    MS_LOG(ERROR) << "get ResizeBilinear attr failed";
    return nullptr;
  }
  if (tfliteAttr->align_corners) {
    prim->set_align_corners(tfliteAttr->align_corners);
  }

  // get shape tensor
  const auto &shape_tensor = tflite_subgraph->tensors.at(tflite_op->inputs.at(1));
  if (shape_tensor == nullptr) {
    MS_LOG(ERROR) << "shape_tensor is null";
    return nullptr;
  }
  const auto &buff = tflite_model->buffers.at(shape_tensor->buffer);
  if (buff == nullptr) {
    MS_LOG(ERROR) << "buff_data is null";
    return nullptr;
  }
  auto buffData = buff->data.data();
  if (buffData != nullptr) {
    prim->set_size({buffData[0], buffData[1]});
  }

  return prim;
}

mindspore::PrimitiveC *TfliteResizeNearestNeighborParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                                const std::unique_ptr<tflite::ModelT> &tflite_model) {
  MS_LOG(ERROR) << "msPrimitiveC slice has not implemented";
  return nullptr;
}

TfliteNodeRegister g_tfliteResizeBilinearParser(tflite::BuiltinOperator_RESIZE_BILINEAR,
                                                new TfliteResizeBilinearParser());
TfliteNodeRegister g_tfliteResizeNearestNeighborParser(tflite::BuiltinOperator_RESIZE_NEAREST_NEIGHBOR,
                                                       new TfliteResizeNearestNeighborParser());
}  // namespace lite
}  // namespace mindspore
