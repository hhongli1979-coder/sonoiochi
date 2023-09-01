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

#include "ops/ops_func_impl/dynamic_stitch.h"

#include <memory>
#include <string>
#include <vector>
#include <utility>
#include "mindapi/src/helper.h"
#include "mindspore/core/ops/nn_ops.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr DynamicStitchFuncImpl::InferShape(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();

  auto indices_base_shape = input_args[kInputIndex0]->GetShape();
  auto indices_tuple_shape = indices_base_shape->cast<abstract::TupleShapePtr>();
  MS_EXCEPTION_IF_NULL(indices_tuple_shape);
  auto indices_size = indices_tuple_shape->size();

  auto data_base_shape = input_args[kInputIndex1]->GetShape();
  auto data_tuple_shape = data_base_shape->cast<abstract::TupleShapePtr>();
  MS_EXCEPTION_IF_NULL(data_tuple_shape);
  auto data_size = data_tuple_shape->size();

  auto indices_base_value = input_args[kInputIndex0]->GetValue();
  auto indices_tuple_value = indices_base_value->cast<ValueSequencePtr>();
  MS_EXCEPTION_IF_NULL(indices_tuple_value);
  const auto &indices_value = indices_tuple_value->value();

  // support input indices dynamic rank
  std::vector<ShapeVector> indices_vector;
  for (size_t i = 0; i < indices_size; i++) {
    auto indices_shape_ptr = (*indices_tuple_shape)[i];
    const auto &indices_shape = indices_shape_ptr->GetShapeVector();
    if (IsDynamicRank(indices_shape)) {
      return std::make_shared<abstract::Shape>(ShapeVector({abstract::Shape::kShapeRankAny}));
    }
    indices_vector.push_back(indices_shape);
  }

  // support input data dynamic rank
  std::vector<ShapeVector> data_vector;
  for (size_t i = 0; i < data_size; i++) {
    auto data_shape_ptr = (*data_tuple_shape)[i];
    const auto &data_shape = data_shape_ptr->GetShapeVector();
    if (IsDynamicRank(data_shape)) {
      return std::make_shared<abstract::Shape>(ShapeVector({abstract::Shape::kShapeRankAny}));
    }
    data_vector.push_back(data_shape);
  }

  bool first_dim_unknown = false;
  int64_t first_dim_size = 0;
  for (size_t i = 0; i < indices_size; i++) {
    auto value_i = indices_value[i];
    if (!value_i->isa<tensor::Tensor>()) {
      first_dim_unknown = true;
      continue;
    }
    auto value_array_opt = GetArrayValue<int32_t>(value_i);
    if (!value_array_opt.has_value()) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name << "', the value of indices[" << i << "] must be not none";
    }
    auto index_i_array = value_array_opt.value();
    if (index_i_array.HasUnknownValue()) {
      first_dim_unknown = true;
      continue;
    }
    const auto &index_i_value = index_i_array.ToVector();
    auto index_i_max = std::max_element(index_i_value.begin(), index_i_value.end());
    first_dim_size = *index_i_max > first_dim_size ? *index_i_max : first_dim_size;
  }

  auto &indices0_shape = indices_vector[0];
  auto &data0_shape = data_vector[0];

  for (size_t i = 1; i < data_size; ++i) {
    auto &indicesi_shape = indices_vector[i];
    auto &datai_shape = data_vector[i];
    if (indicesi_shape.size() > datai_shape.size()) {
      MS_LOG(EXCEPTION) << "The rank of indices[" << i << "] must be <= rank of data[" << i << "]";
    }
  }

  ShapeVector out_shape;
  if (first_dim_unknown) {
    out_shape.push_back(abstract::Shape::kShapeDimAny);
  } else {
    out_shape.push_back(first_dim_size + 1);
  }
  // support input data dynamic shape
  bool data_shape_is_dynamic = false;
  for (size_t i = 0; i < data_size; i++) {
    auto &data_shape = data_vector[i];
    if (IsDynamic(data_shape)) {
      data_shape_is_dynamic = true;
      break;
    }
  }
  if (data_shape_is_dynamic) {
    for (size_t i = indices0_shape.size(); i < data0_shape.size(); ++i) {
      out_shape.push_back(abstract::Shape::kShapeDimAny);
    }
  } else {
    for (size_t i = indices0_shape.size(); i < data0_shape.size(); ++i) {
      out_shape.push_back(data0_shape[i]);
    }
  }
  MS_LOG(INFO) << "output shape: " << out_shape;

  return std::make_shared<abstract::TensorShape>(std::move(out_shape));
}

TypePtr DynamicStitchFuncImpl::InferType(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();

  auto data_tuple_type = input_args[1]->GetType();
  auto data_type = data_tuple_type->cast<TuplePtr>();
  MS_EXCEPTION_IF_NULL(data_type);
  auto data_tuple_size = data_type->size();
  if (data_tuple_size <= 0) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', data tuple size should be greater than 0";
  }

  const auto &data_dtype_list = data_type->elements();
  return data_dtype_list[0]->Clone();
}

int32_t DynamicStitchFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();
  // input0: indices
  auto indices_base_shape = input_args[kInputIndex0]->GetShape();
  auto indices_tuple_shape = indices_base_shape->cast<abstract::TupleShapePtr>();
  MS_EXCEPTION_IF_NULL(indices_tuple_shape);
  auto indices_size = indices_tuple_shape->size();

  // input1: data
  auto data_base_shape = input_args[kInputIndex1]->GetShape();
  auto data_tuple_shape = data_base_shape->cast<abstract::TupleShapePtr>();
  MS_EXCEPTION_IF_NULL(data_tuple_shape);
  auto data_size = data_tuple_shape->size();

  // check tuple size
  if (indices_size != data_size) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', indices_size: " << indices_size
                             << " should be same as data_size: " << data_size;
  }
  if (data_size <= 0) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', data tuple size should be greater than 0";
  }

  std::vector<int64_t> base_extra_dim;
  for (size_t i = 0; i < indices_size; ++i) {
    auto indice_i = (*indices_tuple_shape)[i];
    const auto &indice_shape = indice_i->GetShapeVector();
    auto data_i = (*data_tuple_shape)[i];
    const auto &data_shape = data_i->GetShapeVector();

    if (IsDynamic(indice_shape) || IsDynamic(data_shape)) {
      return OP_CHECK_RETRY;
    }

    int64_t indicei_size = indice_shape.size();
    // shape of `data` must start with shape of `indices`
    std::vector<int64_t> indice_dim(indice_shape);
    std::vector<int64_t> data_dim(data_shape.begin(), data_shape.begin() + indicei_size);
    if (indice_dim != data_dim) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name << "', data[" << i << "].shape: " << data_shape
                               << "does not start with indices[" << i << "].shape: " << indice_shape;
    }

    // the last-(data_dim0-indices_dim0)-dim of data shape must end with same shape.
    if (i == 0) {
      base_extra_dim.assign(data_shape.begin() + indicei_size, data_shape.end());
      continue;
    } else {
      std::vector<int64_t> extra_dim(data_shape.begin() + indicei_size, data_shape.end());
      if (base_extra_dim != extra_dim) {
        MS_EXCEPTION(ValueError) << "For '" << prim_name << "', the last " << base_extra_dim.size()
                                 << " dim of data shape must end with same shape";
      }
    }
  }
  return OP_CHECK_SUCCESS;
}

}  // namespace ops
}  // namespace mindspore
