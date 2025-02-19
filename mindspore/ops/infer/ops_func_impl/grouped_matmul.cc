/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "infer/ops_func_impl/grouped_matmul.h"
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string>
#include <map>
#include <set>
#include <vector>
#include <utility>
#include "abstract/dshape.h"
#include "include/common/utils/utils.h"
#include "ir/anf.h"
#include "ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/helper.h"

namespace mindspore {
namespace ops {
/*
separated means the size of tensorlist not equal 1.
integrated means the size of tensorlist is 1.
split_item        inputs     weight      outputs
      0:      separated     separated    separated
      1:     integrated     b, k, n      separated
      2:      separated     separated    integrated
      3:     integrated     b, k, n      integrated
*/
namespace {
constexpr size_t listInputNum = 7;
constexpr size_t kGmmInputX = 0;
constexpr size_t kGmmInputWeight = 1;
// optional None
constexpr size_t kGmmInputGroupList = 7;
// attr
constexpr size_t kGmmInputSplitItem = 8;
constexpr size_t kGmmInputGroupType = 9;
// TensorShape
constexpr size_t gmmTensor2D = 2;
constexpr size_t gmmTensor3D = 3;
constexpr size_t gmmTensor6D = 6;
// split_item mode
constexpr size_t multiTensor = 0;
constexpr size_t singleTensor = 3;
}  // namespace

int64_t gGroupedMatmulSplitItem = 0;

void GroupedMatmulFuncImpl::CheckSplitItem(const std::string &op_name, const int64_t split_item) const {
  if (split_item != multiTensor && split_item != singleTensor) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', the split_item only support 0 or 3, but got " << split_item;
  }
}

void GroupedMatmulFuncImpl::CheckGroupType(const std::string &op_name, const int64_t group_type) const {
  static std::set<int64_t> valid_group_types{-1, 0, 2};
  if (valid_group_types.find(group_type) == valid_group_types.end()) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', the group_type only support -1, 0, or 2, but got "
                             << group_type;
  }
}

void GroupedMatmulFuncImpl::CheckSplitItemAndGroupType(const std::string &op_name, const int64_t group_type,
                                                       const int64_t split_item) const {
  if (group_type == -1 && split_item != 0) {
    MS_EXCEPTION(ValueError) << "For '" << op_name
                             << "', group_type is -1 (not grouped), the split_item only support 0(multi tensor)"
                             << "but split_item got " << split_item;
  }
  if (group_type == 0 && split_item != singleTensor) {
    MS_EXCEPTION(ValueError) << "For '" << op_name
                             << "', group_type is 0 (group m-axis), the split_item only support 3(one tensor)"
                             << "but split_item got " << split_item;
  }
  if (group_type == 2 && split_item != singleTensor) {
    MS_EXCEPTION(ValueError) << "For '" << op_name
                             << "', group_type is 2 (group k-axis), the split_item only support 3(one tensor)"
                             << "but split_item got " << split_item;
  }
}

void GroupedMatmulFuncImpl::CheckXWShapeForSingle(const std::string &op_name, const ShapeVector &x_shape,
                                                  const ShapeVector &w_shape, size_t expect_x_rank,
                                                  size_t expect_w_rank) const {
  if (x_shape.size() != expect_x_rank) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', when split_item is 3, the x[0] must be " << expect_x_rank
                             << "D Tensor. But got x[0]'s shape: " << x_shape;
  }
  if (w_shape.size() != expect_w_rank) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', when split_item is 3, the w[0] must be " << expect_w_rank
                             << "D Tensor. But got w[0]'s shape :" << w_shape;
  }
  auto x_k = x_shape.back();
  auto w_k = w_shape[w_shape.size() - 2];
  if (x_k != abstract::Shape::kShapeDimAny && w_k != abstract::Shape::kShapeDimAny && x_k != w_k) {
    MS_EXCEPTION(ValueError) << "For '" << op_name
                             << "', x[0] shape should be (m, k), w[0] shape show be(e, k, n) or (k, n)."
                             << "But got x[0]'s shape: " << x_shape << ", w[0]'s shape: " << w_shape;
  }
}

void GroupedMatmulFuncImpl::CheckXWShapeForMulti(const std::string &op_name, const ShapeVector &x_shape,
                                                 const ShapeVector &w_shape, const size_t idx) const {
  if (x_shape.size() < gmmTensor2D || x_shape.size() > gmmTensor6D) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', when split_item is 0, the tensor in x must be 2-6D. But"
                             << idx << "th tensor in x, shape is : " << x_shape;
  }
  if (w_shape.size() != gmmTensor2D) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', when split_item is 0, the tensor in x must be 2-6D. But"
                             << idx << "th tensor in x, shape is : " << x_shape;
  }
  if (x_shape.back() != abstract::Shape::kShapeDimAny && w_shape[0] != abstract::Shape::kShapeDimAny &&
      x_shape.back() != w_shape[0]) {
    MS_EXCEPTION(ValueError) << "For '" << op_name
                             << "' The back in x[i] shape should be equal to the first in w[i] shape. But x[" << idx
                             << "] shape : " << x_shape << ", w[" << idx << "] shape : " << w_shape;
  }
}

void GroupedMatmulFuncImpl::CheckInputType(const std::vector<AbstractBasePtr> &input_args, const std::string &op_name,
                                           const std::string &input_name, const size_t input_idx,
                                           const std::set<TypePtr> &check_list) const {
  // Optional input args must be TensorList. If optional, it is a TensorList which has only a empty Tensor.
  if (input_args[input_idx]->GetType()->isa<TypeNone>()) {
    MS_EXCEPTION(ValueError) << "For " << op_name << ", the input {" << input_name
                             << "}, should be TensorList. but got "
                             << input_args[input_idx]->GetType()->isa<TypeNone>();
  }
  // Check Type
  auto optional_list_ptr = input_args[input_idx]->cast<abstract::AbstractTuplePtr>();
  MS_EXCEPTION_IF_NULL(optional_list_ptr);
  abstract::AbstractTuple optional_list = *optional_list_ptr;
  for (size_t i = 0; i < optional_list.size(); i++) {
    (void)CheckAndConvertUtils::CheckTensorTypeValid(input_name, optional_list[i]->GetType(), check_list, op_name);
  }
}

std::vector<ShapeVector> GroupedMatmulFuncImpl::GetTupleShape(const AbstractBasePtr &arg) const {
  auto tuple_ptr = arg->cast<abstract::AbstractTuplePtr>();
  MS_EXCEPTION_IF_NULL(tuple_ptr);
  std::vector<ShapeVector> tuple_shape;
  for (size_t i = 0; i < tuple_ptr->size(); i++) {
    auto element_shape = (*tuple_ptr)[i]->GetShape()->GetShapeVector();
    (void)tuple_shape.emplace_back(std::move(element_shape));
  }
  return tuple_shape;
}

std::pair<std::vector<std::vector<int64_t>>, std::vector<std::vector<int64_t>>>
GroupedMatmulFuncImpl::FetchInputWeightShapes(const PrimitivePtr &primitive,
                                              const std::vector<AbstractBasePtr> &input_args) const {
  // Get Shape
  std::vector<ShapeVector> tuple_x_shape;
  std::vector<ShapeVector> tuple_w_shape;

  const auto &op_name = primitive->name();
  // Compile phase: the element in input_args is AbstractTuple. (tuple)
  MS_EXCEPTION_IF_NULL(input_args[kGmmInputX]);
  if (input_args[kGmmInputX]->isa<abstract::AbstractTuple>()) {
    // for tensortuple(input arg) in backend split. (AscendConvertTupleInputToDynamicInput pass)
    std::vector<int64_t> dyn_input_sizes;
    for (size_t i = 0; i < listInputNum; ++i) {
      if (input_args[i]->GetType()->isa<TypeNone>()) {
        dyn_input_sizes.push_back(0);
      } else {
        auto tuple_i_ptr = input_args[i]->cast<abstract::AbstractTuplePtr>();
        MS_EXCEPTION_IF_NULL(tuple_i_ptr);
        abstract::AbstractTuple tuple_i = *tuple_i_ptr;
        dyn_input_sizes.push_back(SizeToLong(tuple_i.size()));
      }
    }
    primitive->set_attr("group_info", MakeValue(dyn_input_sizes));  // len of tuple input
    // get tuple_x_shape in compile phase
    tuple_x_shape = GetTupleShape(input_args[kGmmInputX]);
    // get tuple_w_shape in compile phase
    tuple_w_shape = GetTupleShape(input_args[kGmmInputWeight]);
  } else {
    // Runtime phase: the element in input_args is KernelTensor. (tuple is expanded)
    auto tuple_len = GetValue<std::vector<int64_t>>(primitive->GetAttr("group_info"));
    size_t x_idx_end = LongToSize(tuple_len[0]);
    size_t w_idx_end = LongToSize(tuple_len[0] + tuple_len[1]);
    if (w_idx_end >= input_args.size()) {
      MS_EXCEPTION(ValueError) << "For '" << op_name << "The input_len is not equal during the compiler and runtime."
                               << " x_len :" << x_idx_end << ", x_len + w_len :" << w_idx_end
                               << ", total_len: " << input_args.size();
    }

    // Runtime phase: get tuple_x_shape
    std::transform(input_args.begin(), input_args.begin() + x_idx_end, std::back_inserter(tuple_x_shape),
                   [](const AbstractBasePtr &arg) { return arg->GetShape()->GetShapeVector(); });

    // Runtime phase: get tuple_w_shape
    std::transform(input_args.begin() + x_idx_end, input_args.begin() + w_idx_end, std::back_inserter(tuple_w_shape),
                   [](const AbstractBasePtr &arg) { return arg->GetShape()->GetShapeVector(); });
  }

  return std::make_pair(std::move(tuple_x_shape), std::move(tuple_w_shape));
}

BaseShapePtr GroupedMatmulFuncImpl::InferShapeForSingleTensor(const std::string &op_name,
                                                              const std::vector<int64_t> &x_shape,
                                                              const std::vector<int64_t> &w_shape,
                                                              const std::vector<int64_t> &group_list_shape,
                                                              int64_t group_type) const {
  if (MS_LIKELY(!(IsDynamicRank(x_shape) || IsDynamicRank(w_shape)))) {
    static std::map<int64_t, std::pair<size_t, size_t>> expect_xw_ranks{
      {0, std::make_pair(2, 3)},  // group_type 0, split_item 3, x_rank = 2, w_rank = 3
      {2, std::make_pair(2, 2)}   // group_type 2, split_item 3, x_rank = 2, w_rank = 2
    };
    auto &[expect_x_rank, expect_w_rank] = expect_xw_ranks[group_type];
    CheckXWShapeForSingle(op_name, x_shape, w_shape, expect_x_rank, expect_w_rank);
  }

  auto m = IsDynamicRank(x_shape) ? abstract::Shape::kShapeDimAny : x_shape.at(0);
  auto n = IsDynamicRank(w_shape) ? abstract::Shape::kShapeDimAny : w_shape.back();

  std::vector<int64_t> res_shape;
  if (group_type == 0) {
    // x.shape [m, k], w.shape [e, k, n], y.shape [m, n]
    res_shape = std::vector<int64_t>{m, n};
  } else {
    // x.shape [m, k], w.shape [k, n], y.shape [b, m, n]
    auto b = IsDynamic(group_list_shape) ? abstract::Shape::kShapeDimAny : group_list_shape.at(0);
    res_shape = std::vector<int64_t>{b, m, n};
  }
  std::vector<BaseShapePtr> outshape_merge{std::make_shared<abstract::TensorShape>(std::move(res_shape))};
  return std::make_shared<abstract::TupleShape>(outshape_merge);
}

BaseShapePtr GroupedMatmulFuncImpl::InferShapeForMultiTensor(
  const std::string &op_name, const std::vector<std::vector<int64_t>> &tuple_x_shape,
  const std::vector<std::vector<int64_t>> &tuple_w_shape) const {
  if (tuple_x_shape.size() != tuple_w_shape.size()) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', when split_item is 0, x.size() == w.size()."
                             << "But x size: " << tuple_x_shape.size() << ", weight size: " << tuple_w_shape.size();
  }

  std::vector<BaseShapePtr> outshape_list = {};
  for (size_t i = 0; i < tuple_x_shape.size(); i++) {
    const auto &x_shape = tuple_x_shape[i];
    const auto &w_shape = tuple_w_shape[i];
    if (IsDynamicRank(x_shape) || IsDynamicRank(w_shape)) {
      auto any_shape =
        std::make_shared<abstract::TensorShape>(std::vector<int64_t>{abstract::TensorShape::kShapeRankAny});
      (void)outshape_list.emplace_back(any_shape);
    } else {
      CheckXWShapeForMulti(op_name, x_shape, w_shape, i);
      auto res_shape = x_shape;
      res_shape.back() = w_shape[1];  // x[a,b,c,m,n] * w[n,k] = out[a,b,c,m,k]
      (void)outshape_list.emplace_back(std::make_shared<abstract::TensorShape>(std::move(res_shape)));
    }
  }
  return std::make_shared<abstract::TupleShape>(outshape_list);
}

int64_t GroupedMatmulFuncImpl::GetInt64Attr(const std::vector<AbstractBasePtr> &input_args, const size_t idx,
                                            const std::string &op_name, const string &attr_name) const {
  MS_EXCEPTION_IF_NULL(input_args[idx]);
  auto attr_type = input_args[idx]->GetType();
  if (attr_type->isa<TypeNone>()) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', the " << attr_name << " must be a int. Current it's None";
  }
  ValuePtr attr_ptr = input_args[idx]->GetValue();
  auto attr_opt = GetScalarValue<int64_t>(attr_ptr);
  if (MS_UNLIKELY(!attr_opt.has_value())) {
    MS_LOG(EXCEPTION) << "For " << op_name << ", failed to get " << attr_name << "'s value";
  }
  auto attr_value = attr_opt.value();
  return attr_value;
}

BaseShapePtr GroupedMatmulFuncImpl::InferShape(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  const std::string op_name = primitive->name();

  auto split_item = GetInt64Attr(input_args, kGmmInputSplitItem, op_name, "split_item");
  CheckSplitItem(op_name, split_item);
  gGroupedMatmulSplitItem = split_item;

  auto group_type = GetInt64Attr(input_args, kGmmInputGroupType, op_name, "group_type");
  CheckGroupType(op_name, group_type);

  CheckSplitItemAndGroupType(op_name, group_type, split_item);

  auto [tuple_x_shape, tuple_w_shape] = FetchInputWeightShapes(primitive, input_args);
  if (split_item == singleTensor) {
    if (tuple_x_shape.size() == 1 && tuple_w_shape.size() == 1) {
      auto group_list_shape = input_args[kGmmInputGroupList]->GetShape()->GetShapeVector();
      MS_CHECK_VALUE(group_list_shape.size() == 1,
                     CheckAndConvertUtils::FormatCheckIntegerMsg("group_list's rank", group_list_shape.size(), kEqual,
                                                                 1, primitive));
      return InferShapeForSingleTensor(op_name, tuple_x_shape[0], tuple_w_shape[0], group_list_shape, group_type);
    } else {
      MS_EXCEPTION(ValueError) << "For '" << op_name << "', when split_item is 3. the size of x or weight only be 1."
                               << "But x size: " << tuple_x_shape.size() << ", weight size: " << tuple_w_shape.size();
    }
  } else {
    return InferShapeForMultiTensor(op_name, tuple_x_shape, tuple_w_shape);
  }
}

TypePtr GroupedMatmulFuncImpl::InferType(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  const auto &op_name = primitive->name();
  const std::set<TypePtr> xw_input_type = {kFloat16, kBFloat16, kFloat32, kInt8};

  MS_EXCEPTION_IF_NULL(input_args[kGmmInputX]);
  CheckInputType(input_args, op_name, "x", kGmmInputX, xw_input_type);

  MS_EXCEPTION_IF_NULL(input_args[kGmmInputWeight]);
  CheckInputType(input_args, op_name, "weight", kGmmInputWeight, xw_input_type);

  // get split_item and check groups
  MS_EXCEPTION_IF_NULL(input_args[kGmmInputSplitItem]);
  auto split_type = input_args[kGmmInputSplitItem]->GetType();
  if (split_type->isa<TypeNone>()) {
    MS_EXCEPTION(TypeError) << "For '" << op_name << "', the group_type must be a int. Current split_item is None";
  }

  auto split_item = GetValue<int64_t>(input_args[kGmmInputSplitItem]->GetValue());
  CheckSplitItem(op_name, split_item);

  MS_EXCEPTION_IF_NULL(input_args[kGmmInputGroupList]);
  // check group_list
  if (split_item == singleTensor) {
    (void)CheckAndConvertUtils::CheckTensorTypeValid("grouplist", input_args[kGmmInputGroupList]->GetType(), {kInt64},
                                                     op_name);
  } else {
    auto group_list_type = input_args[kGmmInputGroupList]->GetType();
    if (!group_list_type->isa<TypeNone>()) {
      MS_EXCEPTION(ValueError) << "For '" << op_name
                               << "', the group_type must be None when split_item equal to 0, but got "
                               << group_list_type->ToString();
    }
  }

  // support split_item 0 or 3
  std::vector<TypePtr> type_tuple;
  auto x_list_ptr = input_args[kGmmInputX]->cast<abstract::AbstractTuplePtr>();
  MS_EXCEPTION_IF_NULL(x_list_ptr);
  abstract::AbstractTuple x_list = *x_list_ptr;
  for (size_t i = 0; i < x_list.size(); i++) {
    (void)type_tuple.emplace_back(x_list[i]->GetType()->Clone());
  }

  return std::make_shared<Tuple>(std::move(type_tuple));
}

// In compiler get grouplist(not none) for resize
std::set<int64_t> GroupedMatmulFuncImpl::GetValueDependArgIndices() const {
  if (gGroupedMatmulSplitItem == singleTensor) {
    return {kGmmInputGroupList};
  } else {
    return {};
  }
}
}  // namespace ops
}  // namespace mindspore
