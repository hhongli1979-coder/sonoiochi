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

#include "ops/split_v_v2.h"
#include <set>

#include "ops/op_utils.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr SplitVV2InferShape(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, 3L, prim_name);
  auto num_split = GetValue<int64_t>(primitive->GetAttr("num_split"));
  (void)CheckAndConvertUtils::CheckInteger("num_split", num_split, kGreaterEqual, 1, prim_name);

  auto x = abstract::CheckArg<abstract::AbstractTensor>(prim_name, input_args, kInputIndex0);
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x->BuildShape())[kShape];
  auto x_rank = x_shape.size();
  (void)CheckAndConvertUtils::CheckInteger("rank of x", SizeToLong(x_rank), kGreaterEqual, 1L, prim_name);

  std::vector<abstract::BaseShapePtr> shape_tuple;
  if (IsDynamicRank(x_shape)) {
    for (int64_t i = 0; i < num_split; i++) {
      abstract::ShapePtr out_shape = std::make_shared<abstract::Shape>(ShapeVector(UNKNOWN_RANK));
      shape_tuple.push_back(out_shape);
    }
    return std::make_shared<abstract::TupleShape>(shape_tuple);
  }

  int64_t split_dim = 0;
  auto split_dim_arg = input_args[kInputIndex2];
  if (split_dim_arg->isa<abstract::AbstractScalar>()) {
    split_dim = GetValue<int64_t>(split_dim_arg->BuildValue());
  } else if (split_dim_arg->isa<abstract::AbstractTensor>()) {
    auto split_dim_vec = CheckAndConvertUtils::CheckTensorIntValue("split_dim", split_dim_arg->BuildValue(), prim_name);
    if (split_dim_vec.empty()) {
      MS_LOG(EXCEPTION) << "For '" << prim_name << "', the split_dim input tensor is empty";
    }
    split_dim = split_dim_vec[0];
  } else {
    MS_LOG(EXCEPTION) << "For '" << prim_name
                      << "', the second input type should be tensor or scalar, but got invalid abstract type:"
                      << split_dim_arg->type_name() << ".";
  }
  CheckAndConvertUtils::CheckInRange("split_dim", split_dim, kIncludeLeft, {-x_rank, x_rank}, prim_name);
  if (split_dim < 0) {
    split_dim += x_rank;
  }

  std::vector<int64_t> size_splits;
  auto size_splits_arg = input_args[kInputIndex1];
  auto size_splits_value = input_args[kInputIndex1]->BuildValue();
  if (size_splits_arg->isa<abstract::AbstractTuple>()) {
    size_splits = CheckAndConvertUtils::CheckTupleInt("size_splits", size_splits_value, prim_name);
  } else if (size_splits_arg->isa<abstract::AbstractList>()) {
    size_splits = CheckAndConvertUtils::CheckListInt("size_splits", size_splits_value, prim_name);
  } else if (size_splits_value->isa<AnyValue>()) {
    for (int64_t i = 0; i < num_split; i++) {
      auto out_shape = x_shape;
      out_shape[split_dim] = abstract::Shape::SHP_ANY;
      shape_tuple.push_back(std::make_shared<abstract::Shape>(out_shape));
    }
    return std::make_shared<abstract::TupleShape>(shape_tuple);
  } else {
    size_splits = CheckAndConvertUtils::CheckTensorIntValue("size_splits", size_splits_value, prim_name);
  }
  (void)CheckAndConvertUtils::CheckInteger("size of size_splits", size_splits.size(), kEqual, num_split, prim_name);

  if (x_shape[split_dim] == abstract::Shape::SHP_ANY) {
    for (int64_t i = 0; i < num_split; i++) {
      abstract::ShapePtr out_shape = std::make_shared<abstract::Shape>(x_shape);
      shape_tuple.push_back(out_shape);
    }
    return std::make_shared<abstract::TupleShape>(shape_tuple);
  }
  return SplitVBaseInferShape(primitive, x_shape, size_splits, split_dim);
}

TuplePtr SplitVV2InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  return SplitVBaseInferType(prim, input_args);
}
}  // namespace

MIND_API_OPERATOR_IMPL(SplitVV2, BaseOperator);
AbstractBasePtr SplitVV2Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                              const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto infertype = SplitVV2InferType(primitive, input_args);
  auto infershape = SplitVV2InferShape(primitive, input_args);
  return abstract::MakeAbstract(infershape, infertype);
}
REGISTER_PRIMITIVE_EVAL_IMPL(SplitVV2, prim::kPrimSplitVV2, SplitVV2Infer, nullptr, true);
REGISTER_HOST_DEPENDS(kNameSplitVV2, {1, 2});
}  // namespace ops
}  // namespace mindspore
