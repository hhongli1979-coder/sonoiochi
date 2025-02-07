/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "kernel/ascend/pyboost/customize/cov.h"
#include <memory>
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "pyboost/functions/auto_generate/functions.h"
#include "mindspore/ops/ops_utils/op_utils.h"
namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
inline bool is_scalar_tensor_true(const BaseTensorPtr &t) {
  auto t_shape = t->shape();
  auto t_type = t->Dtype();
  if (t_type->type_id() != kNumberTypeBool) {
    return false;
  }
  if (t_shape.size() != 0) {
    return false;
  }
  t->data_sync();
  return static_cast<bool *>(t->data_c())[0];
}
}  // namespace
tensor::BaseTensorPtr CovAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                         const Int64ImmPtr &correction, const std::optional<BaseTensorPtr> &fweights,
                                         const std::optional<BaseTensorPtr> &aweights) {
  MS_LOG(DEBUG) << "Cov Launch start";

  if (input_tensor->shape().size() > kDim2) {
    MS_EXCEPTION(ValueError) << "For Cov, the dim of input should be less or equal to 2"
                             << ", but got dim of input is " << input_tensor->shape().size() << ".";
  }
  if (input_tensor->Dtype()->type_id() == kNumberTypeBool ||
      input_tensor->Dtype()->type_id() == kNumberTypeFloat64 ||
      input_tensor->Dtype()->type_id() == kNumberTypeComplex64 ||
      input_tensor->Dtype()->type_id() == kNumberTypeComplex128) {
    MS_EXCEPTION(TypeError) << "For Cov, " << input_tensor->Dtype() << " is not supported for input.";
  }

  BaseTensorPtr input;
  if (input_tensor->shape().size() != kDim2) {
    std::vector<ValuePtr> shape_2D = {MakeValue<int64_t>(1), MakeValue<int64_t>(-1)};
    ValueTuplePtr input_shape_vtptr = std::make_shared<ValueTuple>(shape_2D);
    input = reshape(input_tensor, input_shape_vtptr);
  } else {
    input = input_tensor;
  }
  int64_t num_observations = input->shape()[kIndex1];

  BaseTensorPtr w = nullptr;
  if (fweights.has_value()) {
    w = fweights.value();
    if (w->shape().size() > kDim1) {
      MS_EXCEPTION(ValueError) << "For Cov, the dim of fweights should be less or equal to 1"
                               << ", but got dim of fweights is " << w->shape().size() << ".";
    }
    if (!PyBoostUtils::IsIntegral(w)) {
      MS_EXCEPTION(TypeError) << "For Cov, fweights type should be int"
                              << ", but got type of fweights is " << w->Dtype() << ".";
    }
    if (w->shape()[kIndex0] != num_observations) {
      MS_EXCEPTION(ValueError) << "For Cov, the numel of fweights should be equal to input observations"
                               << ", but got numel of fweights is " << w->shape()[kIndex0] << ".";
    }
    if (num_observations != 0 && !is_scalar_tensor_true(greater_equal_scalar(min(w), std::make_shared<Int64Imm>(0)))) {
      MS_EXCEPTION(ValueError) << "For Cov, fweights cannot be negative";
    }
  }
  if (aweights.has_value()) {
    const auto &aw = aweights.value();
    if (aw->shape().size() > kDim1) {
      MS_EXCEPTION(ValueError) << "For Cov, the dim of aweights should be less or equal to 1"
                               << ", but got dim of aweights is " << aw->shape().size() << ".";
    }
    if (!PyBoostUtils::IsFloat(aw) || aw->Dtype()->type_id() == kNumberTypeFloat64) {
      MS_EXCEPTION(TypeError) << "For Cov, aweights type should be float"
                              << ", but got type of aweights is " << aw->Dtype() << ".";
    }
    if (aw->shape()[kIndex0] != num_observations) {
      MS_EXCEPTION(ValueError) << "For Cov, the numel of aweights should be equal to input observations"
                               << ", but got numel of aweights is " << aw->shape()[kIndex0] << ".";
    }
    if (num_observations != 0 && !is_scalar_tensor_true(greater_equal_scalar(min(aw), std::make_shared<Int64Imm>(0)))) {
      MS_EXCEPTION(ValueError) << "For Cov, aweights cannot be negative";
    }
    w = (w == nullptr) ? aw : mul(aw, w);
  }

  auto observations_tensor = std::make_shared<BaseTensor>(num_observations);
  BaseTensorPtr w_sum =
    (w == nullptr) ? observations_tensor : sum_ext(w, std::nullopt, std::make_shared<BoolImm>(false), std::nullopt);

  if (w != nullptr && is_scalar_tensor_true(equal(w_sum, std::make_shared<BaseTensor>(0)))) {
    MS_EXCEPTION(ValueError) << "weights sum equals zero, can't be normalized";
  }

  BaseTensorPtr avg;
  BaseTensorPtr sum_term;
  std::vector<ValuePtr> sum_dim_1 = {MakeValue<int64_t>(1)};
  ValueTuplePtr sum_dim_1_vtptr = std::make_shared<ValueTuple>(sum_dim_1);
  if (w == nullptr) {
    sum_term = sum_ext(input, sum_dim_1_vtptr, std::make_shared<BoolImm>(false), std::nullopt);
  } else {
    sum_term = sum_ext(mul(input, w), sum_dim_1_vtptr, std::make_shared<BoolImm>(false), std::nullopt);
  }
  avg = div(sum_term, w_sum);

  BaseTensorPtr norm_factor;
  if (w != nullptr && aweights.has_value() && correction->value() != 0) {
    auto correction_term =
      muls(sum_ext(mul(w, aweights.value()), std::nullopt, std::make_shared<BoolImm>(false), std::nullopt), correction);
    auto div_term = div(correction_term, w_sum);
    norm_factor = sub_ext(w_sum, div_term, std::make_shared<Int64Imm>(1));
  } else {
    auto correction_btptr = std::make_shared<BaseTensor>(correction->value());
    norm_factor = sub_ext(w_sum, correction_btptr, std::make_shared<Int64Imm>(1));
  }

  if (is_scalar_tensor_true(less_equal(norm_factor, std::make_shared<BaseTensor>(0)))) {
    MS_LOG(WARNING) << "cov(): degrees of freedom is <= 0";
    inplace_zero(norm_factor);
  }

  auto expand_dims_term = expand_dims(avg, std::make_shared<Int64Imm>(1));
  input = sub_ext(input, expand_dims_term, std::make_shared<Int64Imm>(1));
  BaseTensorPtr c;
  if (w != nullptr) {
    c = mm_ext(input, t_ext(mul(input, w)));
  } else {
    c = mm_ext(input, t_ext(input));
  }

  auto squeeze_term = div(c, norm_factor);
  const auto output_tensor = squeeze(squeeze_term, std::make_shared<ValueTuple>(std::vector<ValuePtr>({})));
  op->set_outputs({output_tensor});
  MS_LOG(DEBUG) << "Cov Launch end";
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
