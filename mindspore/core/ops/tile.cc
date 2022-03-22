/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include <map>
#include "ops/tile.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
std::vector<int64_t> GetInferShape(const PrimitivePtr &prim, const std::vector<int64_t> &input_shape,
                                   const std::vector<int64_t> &multiples_v) {
  int64_t len_sub = SizeToLong(multiples_v.size() - input_shape.size());
  std::vector<int64_t> infer_shape = input_shape;
  std::vector<int64_t> multiples_w;
  if (len_sub == 0) {
    multiples_w = multiples_v;
  }
  if (len_sub > 0) {
    for (int64_t i = 0; i < len_sub; i++) {
      (void)infer_shape.insert(infer_shape.begin(), 1);
    }
    multiples_w = multiples_v;
  }
  if (len_sub < 0) {
    MS_EXCEPTION(ValueError) << "For '" << prim->name()
                             << "', the length of multiples can not be smaller than the"
                                "length of dimension in input_x";
  }
  for (size_t i = 0; i < multiples_w.size(); i++) {
    if (infer_shape[i] == abstract::Shape::SHP_ANY) {
      continue;
    }
    infer_shape[i] *= multiples_w[i];
  }
  return infer_shape;
}
}  // namespace

REGISTER_PRIMITIVE_C(kNameTile, Tile);
}  // namespace ops
}  // namespace mindspore
