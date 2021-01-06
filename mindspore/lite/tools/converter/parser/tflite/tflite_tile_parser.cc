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
 * distributed under the License is distributed on an AS
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "tools/converter/parser/tflite/tflite_tile_parser.h"
#include <vector>
#include <memory>
#include "c_ops/fusion/tile_fusion.h"

namespace mindspore {
namespace lite {
mindspore::PrimitiveC *TfliteTileParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                               const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = new (std::nothrow) mindspore::TileFusion();
  if (prim == nullptr) {
    MS_LOG(ERROR) << "new TileFusion failed";
    return nullptr;
  }

  MS_ASSERT(tflite_op != nullptr);
  MS_ASSERT(tflite_model != nullptr);
  const auto &tflite_subgraph = tflite_model->subgraphs.front();
  if (tflite_subgraph == nullptr) {
    MS_LOG(ERROR) << "tflite_subgraph is nullptr";
    return nullptr;
  }
  std::vector<int64_t> multiples;
  if (GetTfliteData(tflite_op->inputs[1], tflite_subgraph->tensors, tflite_model->buffers, multiples)) {
    MS_LOG(ERROR) << "get tile -> multiples failed";
    return nullptr;
  }
  std::vector<int64_t> dims(multiples.size(), 0);
  for (size_t i = 0; i < dims.size(); ++i) {
    dims[i] = i;
  }
  prim->set_dims(dims);

  return prim;
}

TfliteNodeRegister g_tfliteTileParser(tflite::BuiltinOperator_TILE, new TfliteTileParser());
}  // namespace lite
}  // namespace mindspore
