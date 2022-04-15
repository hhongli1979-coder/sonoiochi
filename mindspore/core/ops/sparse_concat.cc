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

#include "ops/sparse_concat.h"

#include <set>
#include <string>
#include <vector>

#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
namespace {
bool Merge(int64_t dim1, int64_t dim2, int64_t &out) {
  if (dim1 == dim2) {
    out = dim1;
    return true;
  } else if (dim2 == -1) {
    out = dim1;
    return true;
  } else if (dim1 == -1) {
    out = dim2;
    return true;
  }
  return false;
}
bool Merge(const std::vector<int64_t> &s0, const std::vector<int64_t> &s1,
           std::vector<int64_t> &out) {
  // Same shape and unknown rank
  std::vector<int64_t> UNKNOWN_RANK = {-2};
  if (s0 == s1) {
    out = s0;
    return true;
  } else if (s1 == UNKNOWN_RANK) {
    out = s0;
    return true;
  } else if (s0 == UNKNOWN_RANK) {
    out = s1;
    return true;
  }

  const size_t rank = s0.size();
  if (s1.size() != rank) {
    return false;
  }

  // Check if each dims equal
  bool return_s0 = true;
  bool return_s1 = true;
  for (size_t i = 0; i < rank; i++) {
    int64_t d0 = s0[i];
    int64_t d1 = s1[i];
    if (d0 == -1) {
      if (d1 != -1) {
        return_s0 = false;
      }
    } else if (d1 == -1) {
      return_s1 = false;
    } else if (d0 != d1) {
      return false;
    }
  }

  if (return_s0 || return_s1) {
    out = return_s0 ? s0 : s1;
    return true;
  }

  // Merge dims
  std::vector<int64_t> dims(rank, 0);
  for (size_t i = 0; i < rank; ++i) {
    // Invariant for merge was checked earlier, so CHECK is ok.
    if (Merge(s0[i], s1[i], dims[i]) == false) {
      return false;
    }
  }

  out = dims;
  return true;
}

bool Add(int64_t dim1, int64_t dim2, int64_t &out) {
  if (dim1 == 0) {
    out = dim2;
  } else if (dim2 == 0) {
    out = dim1;
  } else if ((dim1 == -1) || (dim2 == -1)) {
    out = -1;
  } else {
    const int64_t sum = dim1 + dim2;
    if (sum < 0) {
      return false;
    }
    out = sum;
  }
  return true;
}
abstract::TupleShapePtr SparseConcatInferShape(
    const PrimitivePtr &primitive,
    const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  int64_t n;
  int64_t concat_dim_attr_;
  n = GetValue<int64_t>(primitive->GetAttr("N"));
  concat_dim_attr_ = GetValue<int64_t>(primitive->GetAttr("concat_dim"));
  int64_t output_row_count = 0;
  int64_t output_indice_cols = -1;
  std::vector<int64_t> out_shape = {-2};
  (void)CheckAndConvertUtils::CheckInteger("attr N", n, kGreaterThan, 1,
                                           prim_name);
  (void)CheckAndConvertUtils::CheckInteger(
      "input numbers", SizeToLong(input_args.size()), kEqual, n * 3, prim_name);
  for (int i = 0; i < n; i++) {
    // Get parameters
    auto ind_shape = input_args[i]->BuildShape();
    auto val_shape = input_args[i + n]->BuildShape();
    auto shape_shape = input_args[i + 2 * n]->BuildShape();

    // Check shape
    auto ind_shape_vec =
        CheckAndConvertUtils::ConvertShapePtrToShapeMap(ind_shape)[kShape];
    auto ind_rank = SizeToLong(ind_shape_vec.size());
    (void)CheckAndConvertUtils::CheckInteger("ind_rank", ind_rank, kEqual, 2,
                                             prim_name);

    auto val_shape_vec =
        CheckAndConvertUtils::ConvertShapePtrToShapeMap(val_shape)[kShape];
    auto val_rank = SizeToLong(val_shape_vec.size());
    (void)CheckAndConvertUtils::CheckInteger("val_rank", val_rank, kEqual, 1,
                                             prim_name);

    auto shape_shape_vec =
        CheckAndConvertUtils::ConvertShapePtrToShapeMap(shape_shape)[kShape];
    auto shape_rank = SizeToLong(shape_shape_vec.size());
    (void)CheckAndConvertUtils::CheckInteger("shape_rank", shape_rank, kEqual,
                                             1, prim_name);

    int64_t numDim = 0;
    if (Merge(ind_shape_vec[0], val_shape_vec[0], numDim) != true) {
      MS_EXCEPTION(ValueError)
          << "failed to call Merge function for dim of indices and values.";
    }
    if (Add(output_row_count, numDim, output_row_count) != true) {
      MS_EXCEPTION(ValueError) << "failed to call Merge function to add dim.";
    }
    if (Merge(output_indice_cols, ind_shape_vec[1], output_indice_cols) !=
        true) {
      MS_EXCEPTION(ValueError)
          << "failed to call Merge function for dim of output and indice.";
    }
    if (Merge(out_shape, shape_shape_vec, out_shape) != true) {
      MS_EXCEPTION(ValueError)
          << "failed to call Merge function for shape of output and shape.";
    }
  }
  const int input_rank = output_indice_cols;
  const int concat_dim =
      (concat_dim_attr_ < 0) ? input_rank + concat_dim_attr_ : concat_dim_attr_;
  if (concat_dim < 0 || concat_dim >= input_rank) {
    MS_EXCEPTION(ValueError) << "concat_dim must be [" << -input_rank << ","
                             << input_rank << "),but get" << concat_dim_attr_;
  }
  ShapeVector output_indices_vec = {output_row_count, output_indice_cols};
  ShapeVector output_values_vec = {output_row_count};
  ShapeVector output_shape_vec = out_shape;

  std::vector<abstract::BaseShapePtr> shape_tuple;
  abstract::ShapePtr output_indices_shape =
      std::make_shared<abstract::Shape>(output_indices_vec);
  abstract::ShapePtr output_values_shape =
      std::make_shared<abstract::Shape>(output_values_vec);
  abstract::ShapePtr output_shape =
      std::make_shared<abstract::Shape>(output_shape_vec);

  shape_tuple.push_back(output_indices_shape);
  shape_tuple.push_back(output_values_shape);
  shape_tuple.push_back(output_shape);
  return std::make_shared<abstract::TupleShape>(shape_tuple);
}

TuplePtr SparseConcatInferType(const PrimitivePtr &prim,
                               const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto prim_name = prim->name();
  int64_t n;
  n = GetValue<int64_t>(prim->GetAttr("N"));
  (void)CheckAndConvertUtils::CheckInteger(
      "input numbers", SizeToLong(input_args.size()), kEqual, n * 3, prim_name);
  auto base_type = input_args[n]->BuildType();
  for (int i = 0; i < n; i++) {
    auto ind_type = input_args[i]->BuildType();
    auto val_type = input_args[i + n]->BuildType();
    auto sha_type = input_args[i + 2 * n]->BuildType();
    if (*base_type != *val_type) {
      MS_EXCEPTION(TypeError) << prim_name << "All values type must be same.";
    }
    CheckAndConvertUtils::CheckTensorTypeValid("indices", ind_type, {kInt64},
                                               prim->name());
    CheckAndConvertUtils::CheckTensorTypeValid("shapes", sha_type, {kInt64},
                                               prim->name());
  }
  auto type = CheckAndConvertUtils::CheckTensorTypeValid(
      "values", base_type, common_valid_types_with_complex_and_bool,
      prim->name());
  std::vector<TypePtr> type_tuple;
  type_tuple.push_back(kInt64);
  type_tuple.push_back(type);
  type_tuple.push_back(kInt64);
  return std::make_shared<Tuple>(type_tuple);
}
}  // namespace
MIND_API_BASE_IMPL(SparseConcat, PrimitiveC, BaseOperator);

AbstractBasePtr SparseConcatInfer(
    const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
    const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto infertype = SparseConcatInferType(primitive, input_args);
  auto infershape = SparseConcatInferShape(primitive, input_args);
  return abstract::MakeAbstract(infershape, infertype);
}
REGISTER_PRIMITIVE_EVAL_IMPL(SparseConcat, prim::kPrimSparseConcat,
                             SparseConcatInfer, nullptr, true);

}  // namespace ops
}  // namespace mindspore
