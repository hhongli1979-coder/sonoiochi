/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "mindapi_c/ir/shape.h"
#include "mindapi_c/src/helper.h"
#include "abstract/dshape.h"

using ShapeImpl = mindspore::abstract::Shape;

ShapeHandle MSShapeCreate(ResMgrHandle res_mgr, const __INT64_TYPE__ shape[], size_t dim) {
  if (res_mgr == nullptr || shape == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [shape] are nullptr.";
    return nullptr;
  }
  ShapeVector shape_vec(shape, shape + dim);
  auto shape_node = std::make_shared<ShapeImpl>(shape_vec);
  return WrapSrcPtr(res_mgr, shape_node);
}

size_t MSShapeGetDim(const ShapeHandle shape_node, STATUS *error) {
  if (shape_node == nullptr || error == nullptr) {
    MS_LOG(ERROR) << "Input Handle [shape_node] or [error] are nullptr.";
    *error = RET_NULL_PTR;
    return 0;
  }
  auto shape_impl = GetSrcPtr<ShapeImpl>(shape_node);
  auto shape = shape_impl->shape();
  *error = RET_OK;
  return shape.size();
}

STATUS MSShapeGetShape(const ShapeHandle shape_node, __INT64_TYPE__ shape[]) {
  if (shape_node == nullptr || shape == nullptr) {
    MS_LOG(ERROR) << "Input Handle [shape_node] or [shape] are nullptr.";
    return RET_NULL_PTR;
  }
  auto shape_impl = GetSrcPtr<ShapeImpl>(shape_node);
  auto shape_vec = shape_impl->shape();
  auto dims = shape_vec.size();
  for (size_t i = 0; i < dims; i++) {
    shape[i] = shape_vec[i];
  }
  return RET_OK;
}
