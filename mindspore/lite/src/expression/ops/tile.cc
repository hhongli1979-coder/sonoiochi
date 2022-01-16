/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "src/expression/ops/tile.h"
#include "src/expression/ops.h"
#include "nnacl/base/tile_base.h"

namespace mindspore {
namespace lite {
TileM::TileM(const std::vector<int> &multiples) : Node() {
  expr()->SetSize(2);
  TileParameter *param = reinterpret_cast<TileParameter *>(malloc(sizeof(TileParameter)));
  if (param == nullptr) {
    MS_LOG(ERROR) << " cannot allocate ConvParameter";
    return;
  }
  memset(param, 0, sizeof(TileParameter));
  for (size_t i = 0; i < multiples.size(); ++i) {
    param->dims_[i] = multiples.at(i);
  }
  param->dims_size_ = multiples.size();
  SetOpParam(param);
  set_name(UniqueName("Tile"));
  set_primitive(schema::PrimitiveType_TileFusion);
  Node::CreateConstTensor(1, {static_cast<int32_t>(multiples.size())}, kNumberTypeInt32, KHWC, "axis",
                          multiples.data());
}
std::unique_ptr<mindspore::schema::CNodeT> TileM::CreateCNode(std::vector<uint32_t> inputIndex,
                                                             std::vector<uint32_t> outputIndex) {
  auto tile_param = reinterpret_cast<const TileParameter *>(OpParam());
  auto tile_node = Node::CreateCNode(inputIndex, outputIndex);
  auto prim = new schema::TileFusionT;
  for (size_t i = 0; i < tile_param->dims_size_; i++) {
    prim->dims.push_back(tile_param->dims_[i]);
  }
  tile_node->primitive->value.value = prim;
  return tile_node;
}

namespace NN {
Node *Tile(const std::vector<int> &multiples) {
  auto node = new TileM(multiples);
  return node;
}
}  // namespace NN

}  // namespace lite
}  // namespace mindspore

