/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_POOL_AND_TILE_H_
#define MINDSPORE_CORE_OPS_POOL_AND_TILE_H_
#include <vector>
#include <string>
#include <memory>
#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace ops {
constexpr auto kNamePoolAndTile = "PoolAndTile";
/// \brief Pool And Tile
/// Refer to Python API @ref mindspore.ops.PoolAndTile for more details.
class OPS_API PoolAndTile : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(PoolAndTile);
  /// \brief Constructor.
  PoolAndTile() : BaseOperator(kNamePoolAndTile) { InitIOName({"x", "length_map", "output_shape"}, {"output"}); }
  explicit PoolAndTile(const std::string &op_name) : BaseOperator(op_name) {
    InitIOName({"x", "length_map", "output_shape"}, {"output"});
  }
  /// \brief Init drop_last. Refer to the initialization of Python API @ref mindspore.ops.PoolAndTile.
  void Init(const bool drop_last = true);
  bool GetDropLast() const;
};

abstract::AbstractBasePtr PoolAndTileInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                           const std::vector<abstract::AbstractBasePtr> &input_args_abs);

using PoolAndTilePtr = std::shared_ptr<PoolAndTile>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_CLIP_BY_NORM_H_
