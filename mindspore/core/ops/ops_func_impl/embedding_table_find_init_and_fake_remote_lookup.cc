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

#include <map>
#include <vector>

#include "ops/ops_func_impl/embedding_table_find_and_init.h"
#include "ops/ops_func_impl/fake_remote_lookup_uniqued.h"
#include "ops/ops_func_impl/embedding_utils.h"
#include "ops/op_utils.h"
#include "ops/op_enum.h"
#include "mindapi/base/types.h"
#include "utils/shape_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
constexpr int64_t kKeyDimOne = 1;
constexpr int64_t kKeyDimTwo = 2;

int32_t CommonCheckValidation(const PrimitivePtr &primitive) {
  MS_EXCEPTION_IF_NULL(primitive);
  const auto &prim_name = primitive->name();

  auto initializer_mode = GetValue<std::string>(ib->GetAttr("initializer_mode"));
  const static std::set<std::string> valid_initializer_mode_set{"truncated_normal", "constant", "random_uniform"};
  if (MS_UNLIKELY(valid_initializer_mode_set.find(initializer_mode) == valid_initializer_mode_set.end())) {
    MS_EXCEPTION(ValueError)
      << "For " << prim_name
      << ", initializer_mode must be 'truncated_normal', 'constant' or 'random_uniform', but got " << initializer_mode
      << ".";
  }

  auto filter_mode = GetValue<std::string>(ib->GetAttr("filter_mode"));
  if (MS_UNLIKELY(filter_mode != "no_filter" && filter_mode != "counter")) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", filter_mode should be counter or no_filter, but got "
                             << filter_mode << ".";
  }

  const static std::set<std::string> valid_optimizer_mode_set{"adam", "adamw", "adagrad", ""};
  auto optimizer_mode = GetValue<std::string>(ib->GetAttr("optimizer_mode"));
  if (MS_UNLIKELY(valid_optimizer_mode_set.find(optimizer_mode) == valid_optimizer_mode_set.end())) {
    MS_EXCEPTION(ValueError) << "For " << prim_name
                             << ", optimizer_mode must be 'adam', 'adamw', 'adagrad' or '', but got " << optimizer_mode
                             << ".";
  }

  // auto backward_mode_opt = GetScalarValue<int64_t>(input_args[backward_mode_idx]->GetValue());
  // if (MS_UNLIKELY(!backward_mode_opt.has_value())) {
  //   return OP_CHECK_RETRY;
  // }
  // auto backward_mode = static_cast<BackwardMode>(backward_mode_opt.value());
  // static std::set<int64_t> valid_backward_mode_set{BackwardMode::APPLYA_ADAM, BackwardMode::APPLYA_ADAMW,
  //                                                  BackwardMode::APPLY_ADA_GRAD, BackwardMode::APPLY_FTRL};
  // if (MS_UNLIKELY(valid_backward_mode_set.find(backward_mode) == valid_backward_mode_set.end())) {
  //   MS_EXCEPTION(ValueError) << "For " << prim_name
  //                            << ", backward_mode must be 'adam', 'adamw', 'ftrl' or 'adagrad' , but got "
  //                            << backward_mode << ".";
  // }

  // static std::unordered_map<BackwardMode, std::tuple<size_t, size_t, size_t> > expect_backward_params_size{
  //   {BackwardMode::APPLYA_ADAM, std::make_tuple(1, 6, 1)},
  //   {BackwardMode::APPLYA_ADAMW, std::make_tuple(1, 7, 3)},
  //   {BackwardMode::APPLY_ADA_GRAD, std::make_tuple(1, 1, 1)},
  //   {BackwardMode::APPLY_FTRL, std::make_tuple(0, 4, 1)}};
  // const auto &expect_size = expect_backward_params_size[backward_mode];

  // auto int_params_opt = GetArrayValue<int64_t>(input_args[backward_int_params_idx]);
  // auto float_params_opt = GetArrayValue<pyfloat>(input_args[backward_float_params_idx]);
  // auto bool_params_opt = GetArrayValue<bool>(input_args[backward_bool_params_idx]);
  // if (MS_UNLIKELY(!float_params_opt.has_value() || !bool_params_opt.has_value() || !int_params_opt.has_value())) {
  //   MS_LOG(EXCEPTION) << "For " << prim_name
  //                     << ", failed to get backward_int_params, backward_float_params or backward_bool_params.";
  // }
  // auto int_params_size = int_params_opt.value().size();
  // auto float_params_size = float_params_opt.value().size();
  // auto bool_params_size = bool_params_opt.value().size();
  // if (MS_UNLIKELY(std::make_tuple(int_params_size, float_params_size, bool_params_size) != expect_size)) {
  //   MS_LOG(EXCEPTION)
  //     << "For " << prim_name
  //     << ", the length of backward_int_params, backward_float_params and backward_bool_params should be "
  //     << std::get<kIndex0>(expect_size) << ", " << std::get<kIndex1>(expect_size) << " and "
  //     << std::get<kIndex2>(expect_size) << ", but got " << int_params_size << ", " << float_params_size << " and "
  //     << bool_params_size << ".";
  // }

  return OP_CHECK_SUCCESS;
}

BaseShapePtr CommonInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  CheckTensorScalarRank(primitive, input_args[kIndex0], "table_id");

  std::vector<int64_t> output_shape(kIndex2, abstract::TensorShape::kShapeDimAny);
  auto keys_shape_ptr = input_args[kIndex1]->GetShape();
  MS_EXCEPTION_IF_NULL(keys_shape_ptr);
  const auto &keys_shape = keys_shape_ptr->GetShapeVector();
  if (MS_LIKELY(!IsDynamicRank(keys_shape))) {
    auto keys_dims = SizeToLong(keys_shape.size());
    MS_CHECK_VALUE(keys_dims >= kKeyDimOne && keys_dims <= kKeyDimTwo,
                   CheckAndConvertUtils::FormatCheckInRangeMsg<int64_t>(
                     "rank of keys", SizeToLong(keys_shape.size()), kIncludeBoth, {kKeyDimOne, kKeyDimTwo}, primitive));
    output_shape[0] = keys_shape[0];
  }

  auto embedding_dim = GetScalarValue<int64_t>(ib->GetAttr("embedding_dim")).value();
  MS_CHECK_VALUE(embedding_dim > 0, CheckAndConvertUtils::FormatCheckIntegerMsg("embedding_dim", embedding_dim,
                                                                                kGreaterThan, int64_t(0), primitive));
  output_shape[kIndex1] = embedding_dim;

  return std::make_shared<abstract::TensorShape>(std::move(output_shape));
}

TypePtr CommonInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const auto &prim_name = primitive->name();

  const auto &table_id_type = input_args[kIndex0]->GetType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("table_id", table_id_type, {kInt32}, prim_name);

  const auto &keys_type = input_args[kIndex1]->GetType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("keys", keys_type, {kInt64}, prim_name);

  return std::make_shared<TensorType>(kFloat32);
}
}  // namespace

BaseShapePtr EmbeddingTableFindAndInitFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                           const std::vector<AbstractBasePtr> &input_args) const {
  return CommonInferShape(primitive, input_args);
}

TypePtr EmbeddingTableFindAndInitFuncImpl::InferType(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args) const {
  return CommonInferType(primitive, input_args);
}

int32_t EmbeddingTableFindAndInitFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                           const std::vector<AbstractBasePtr> &input_args) const {
  auto ret_normal = CommonCheckValidation(primitive);
  return ret_normal;
}

BaseShapePtr FakeRemoteLookupUniquedFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                         const std::vector<AbstractBasePtr> &input_args) const {
  return CommonInferShape(primitive, input_args);
}

TypePtr FakeRemoteLookupUniquedFuncImpl::InferType(const PrimitivePtr &primitive,
                                                   const std::vector<AbstractBasePtr> &input_args) const {
  return CommonInferType(primitive, input_args);
}

int32_t FakeRemoteLookupUniquedFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                         const std::vector<AbstractBasePtr> &input_args) const {
  auto ret_normal = CommonCheckValidation(primitive);
  return ret_normal;
}
}  // namespace ops
}  // namespace mindspore
