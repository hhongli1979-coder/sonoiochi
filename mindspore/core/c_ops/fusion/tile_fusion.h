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

#ifndef MINDSPORE_CORE_C_OPS_TILE_FUSION_H_
#define MINDSPORE_CORE_C_OPS_TILE_FUSION_H_
#include <vector>

#include "c_ops/tile.h"
#include "c_ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
constexpr auto kNameTileFusion = "TileFusion";
class TileFusion : public Tile {
 public:
  MS_DECLARE_PARENT(TileFusion, Tile);
  void Init(const std::vector<int64_t> &dims, const ActivationType &activation_type = NO_ACTIVATION);
  void set_dims(const std::vector<int64_t> &dims);
  void set_activation_type(const ActivationType &activation_type);
  std::vector<int64_t> get_dims() const;
  ActivationType get_activation_type() const;
};
}  // namespace mindspore

#endif  // MINDSPORE_CORE_C_OPS_TILE_FUSION_H_
