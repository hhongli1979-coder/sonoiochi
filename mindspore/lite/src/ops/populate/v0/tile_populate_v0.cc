/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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

#include "src/ops/primitive_c.h"
#include "src/ops/populate/populate_register.h"
#include "nnacl/fp32/tile_fp32.h"

namespace mindspore {
namespace lite {
namespace {
OpParameter *PopulateTileParameter(const void *prim) {
  auto *primitive = static_cast<const schema::v0::Primitive *>(prim);
  auto tile_prim = primitive->value_as_Tile();
  TileParameter *tile_param = reinterpret_cast<TileParameter *>(malloc(sizeof(TileParameter)));
  if (tile_param == nullptr) {
    MS_LOG(ERROR) << "malloc TileParameter failed.";
    return nullptr;
  }
  memset(tile_param, 0, sizeof(TileParameter));
  tile_param->op_parameter_.type_ = primitive->value_type();
#ifdef SUPPORT_TRAIN
  auto multiples = tile_prim->multiples();
  tile_param->in_dim_ = multiples->size();
  for (int i = 0; i < tile_param->in_dim_; ++i) {
    tile_param->multiples_[i] = *(multiples->begin() + i);
  }
#else
  auto dims = tile_prim->dims();
  auto multiples = tile_prim->multiples();
  for (size_t i = 0; i < kDimension_4d; ++i) {
    tile_param->multiples_[i] = 1;
  }
  if (dims->size() != 0 && multiples->size() != 0) {
    for (size_t i = 0; i < dims->size(); ++i) {
      tile_param->multiples_[dims->data()[i]] = multiples->data()[i];
    }
  }
#endif
  tile_param->dims_size_ = tile_prim->dims()->size();
  tile_param->multiples_size_ = tile_prim->multiples()->size();
  return reinterpret_cast<OpParameter *>(tile_param);
}
}  // namespace

Registry g_tileV0ParameterRegistry(schema::v0::PrimitiveType_Tile, PopulateTileParameter, SCHEMA_V0);
}  // namespace lite
}  // namespace mindspore
