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

#include "ops/ifmr.h"
#include <memory>
#include <set>
#include <vector>
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr IFMRInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  const size_t ifmr_input_num = 4;
  MS_EXCEPTION_IF_CHECK_FAIL(input_args.size() == ifmr_input_num,
                             "IFMR's input size should be 4 but got " + std::to_string(input_args.size()));
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }

  MS_EXCEPTION_IF_CHECK_FAIL(input_args[kInputIndex1]->BuildShape()->isa<abstract::Shape>(),
                             prim_name + ": data_min has no abstract:Shape.");
  auto data_min_shape_element = input_args[kInputIndex1]->BuildShape()->cast<abstract::ShapePtr>();
  auto data_min_shape = data_min_shape_element->shape();

  MS_EXCEPTION_IF_CHECK_FAIL(input_args[kInputIndex2]->BuildShape()->isa<abstract::Shape>(),
                             prim_name + ": data_max has no abstract:Shape.");
  auto data_max_shape_element = input_args[kInputIndex2]->BuildShape()->cast<abstract::ShapePtr>();
  auto data_max_shape = data_max_shape_element->shape();

  MS_EXCEPTION_IF_CHECK_FAIL(input_args[kInputIndex3]->BuildShape()->isa<abstract::Shape>(),
                             prim_name + ": cumsum has no abstract:Shape.");
  auto cumsum_shape_element = input_args[kInputIndex3]->BuildShape()->cast<abstract::ShapePtr>();
  auto cumsum_shape = cumsum_shape_element->shape();

  size_t batch_rank = 0;
  if (primitive->HasAttr(kBatchRank)) {
    batch_rank = GetValue<int64_t>(primitive->GetAttr(kBatchRank));
  }
  ShapeVector out_shape;
  if (batch_rank == 0) {
    const ShapeVector required_shape{1};
    MS_EXCEPTION_IF_CHECK_FAIL(data_min_shape.empty() || data_min_shape == required_shape,
                               prim_name + ": data_min must be a scalar or its shape must be {1}.");
    MS_EXCEPTION_IF_CHECK_FAIL(data_max_shape.empty() || data_max_shape == required_shape,
                               prim_name + ": data_max must be a scalar or its shape must be {1}.");
    MS_EXCEPTION_IF_CHECK_FAIL(cumsum_shape.size() == 1, prim_name + ": cumsum must be a vector.");
    out_shape = {1};
  } else {
    MS_EXCEPTION_IF_CHECK_FAIL(input_args[kInputIndex0]->BuildShape()->isa<abstract::Shape>(),
                               prim_name + ": data has no abstract:Shape.");
    auto data_element = input_args[kInputIndex0]->BuildShape()->cast<abstract::ShapePtr>();
    auto data_shape = data_element->shape();
    const std::vector<int64_t> kUnknownShape = {-2};
    size_t valid_rank = batch_rank + 1;
    MS_EXCEPTION_IF_CHECK_FAIL(data_shape == kUnknownShape || data_shape.size() > batch_rank,
                               prim_name +
                                 ": in case of vmap, data's shape-rank is invalid, which should be more than " +
                                 std::to_string(batch_rank) + ", now is " + std::to_string(data_shape.size()) + ".");
    MS_EXCEPTION_IF_CHECK_FAIL(
      data_min_shape == kUnknownShape || data_min_shape.size() == batch_rank || data_min_shape.size() == valid_rank,
      prim_name + ": in case of vmap, data_min's shape-rank is invalid, which should be " + std::to_string(batch_rank) +
        " or " + std::to_string(valid_rank) + ", now is " + std::to_string(data_min_shape.size()) + ".");
    MS_EXCEPTION_IF_CHECK_FAIL(
      data_max_shape == kUnknownShape || data_max_shape.size() == batch_rank || data_max_shape.size() == valid_rank,
      prim_name + ": in case of vmap, data_max's shape-rank is invalid, which should be " + std::to_string(batch_rank) +
        " or " + std::to_string(valid_rank) + ", now is " + std::to_string(data_max_shape.size()) + ".");
    MS_EXCEPTION_IF_CHECK_FAIL(cumsum_shape == kUnknownShape || cumsum_shape.size() == valid_rank,
                               prim_name + ": in case of vmap, cumsum's shape-rank is invalid, which should be " +
                                 std::to_string(valid_rank) + ", now is " + std::to_string(cumsum_shape.size()) + ".");
    if (data_shape.size() > batch_rank) {
      out_shape.insert(out_shape.end(), data_shape.begin(), data_shape.begin() + batch_rank);
    } else if (data_min_shape.size() >= batch_rank) {
      out_shape.insert(out_shape.end(), data_min_shape.begin(), data_min_shape.begin() + batch_rank);
    } else if (data_max_shape.size() >= batch_rank) {
      out_shape.insert(out_shape.end(), data_max_shape.begin(), data_max_shape.begin() + batch_rank);
    } else if (cumsum_shape.size() > batch_rank) {
      out_shape.insert(out_shape.end(), cumsum_shape.begin(), cumsum_shape.begin() + batch_rank);
    } else {
      out_shape.insert(out_shape.end(), batch_rank, -1);
    }
    out_shape.push_back(1);
  }
  auto out_shape_ptr = std::make_shared<abstract::Shape>(out_shape);
  abstract::BaseShapePtrList out_shape_list = {out_shape_ptr, out_shape_ptr};
  return std::make_shared<abstract::TupleShape>(out_shape_list);
}

TuplePtr IFMRInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  const size_t ifmr_input_num = 4;
  MS_EXCEPTION_IF_CHECK_FAIL(input_args.size() == ifmr_input_num,
                             "IFMR's input size should be 4 but got " + std::to_string(input_args.size()));
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  std::set<TypePtr> valid_type = {kFloat16, kFloat32};
  CheckAndConvertUtils::CheckTensorTypeValid("data", input_args[kInputIndex0]->BuildType(), valid_type, prim_name);
  CheckAndConvertUtils::CheckTensorTypeValid("data_min", input_args[kInputIndex1]->BuildType(), valid_type, prim_name);
  CheckAndConvertUtils::CheckTensorTypeValid("data_max", input_args[kInputIndex2]->BuildType(), valid_type, prim_name);
  CheckAndConvertUtils::CheckTensorTypeValid("cumsum", input_args[kInputIndex3]->BuildType(), {kInt32}, prim_name);
  return std::make_shared<Tuple>(std::vector<TypePtr>{kFloat32, kFloat32});
}
}  // namespace

void IFMR::Init(const float min_percentile, const float max_percentile, const std::vector<float> &search_range,
                const float search_step, const bool with_offset) {
  this->set_min_percentile(min_percentile);
  this->set_max_percentile(max_percentile);
  this->set_search_range(search_range);
  this->set_search_step(search_step);
  this->set_with_offset(with_offset);
}

void IFMR::set_min_percentile(const float min_percentile) {
  (void)this->AddAttr(kMinPercentile, api::MakeValue(min_percentile));
}

void IFMR::set_max_percentile(const float max_percentile) {
  (void)this->AddAttr(kMaxPercentile, api::MakeValue(max_percentile));
}

void IFMR::set_search_range(const std::vector<float> &search_range) {
  (void)this->AddAttr(kSearchRange, api::MakeValue(search_range));
}

void IFMR::set_search_step(const float search_step) { (void)this->AddAttr(kSearchStep, api::MakeValue(search_step)); }

void IFMR::set_with_offset(const bool with_offset) { (void)this->AddAttr(kWithOffset, api::MakeValue(with_offset)); }

float IFMR::get_min_percentile() const { return GetValue<float>(GetAttr(kMinPercentile)); }

float IFMR::get_max_percentile() const { return GetValue<float>(GetAttr(kMaxPercentile)); }

std::vector<float> IFMR::get_search_range() const { return GetValue<std::vector<float>>(GetAttr(kSearchRange)); }

float IFMR::get_search_step() const { return GetValue<float>(GetAttr(kSearchStep)); }

bool IFMR::get_with_offset() const { return GetValue<bool>(GetAttr(kWithOffset)); }

AbstractBasePtr IFMRInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) {
  auto infer_type = IFMRInferType(primitive, input_args);
  auto infer_shape = IFMRInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
MIND_API_OPERATOR_IMPL(IFMR, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(IFMR, prim::kPrimIFMR, IFMRInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
