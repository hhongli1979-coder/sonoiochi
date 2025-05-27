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

#include "mindspore/ccsrc/pyboost/customize/dropout_add_layer_norm.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <vector>

#include "mindspore/ops/ops_utils/op_constants.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "mindspore/ccsrc/pyboost/functions/auto_generate/functions.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
template <typename T>
ValueTuplePtr MakeValueTuple(const std::vector<T> &values) {
  std::vector<ValuePtr> elements;
  std::transform(values.begin(), values.end(), std::back_inserter(elements), MakeValue<T>);
  return std::make_shared<ValueTuple>(elements);
}

inline void CheckDropoutAddLayerNorm(const BaseTensorPtr &x0, const BaseTensorPtr &weight,
                                     const std::optional<BaseTensorPtr> &residual,
                                     const std::optional<BaseTensorPtr> &bias,
                                     const std::optional<BaseTensorPtr> &rowscale,
                                     const std::optional<BaseTensorPtr> &layerscale,
                                     const FP32ImmPtr &dropout_p_imm, const FP32ImmPtr &epsilon_imm) {
  auto x0_dtype = x0->data_type();
  auto weight_dtype = weight->data_type();

  if (x0_dtype == kNumberTypeBFloat16 && weight_dtype == kNumberTypeFloat16) {
    MS_EXCEPTION(TypeError) << "For DropoutAddLayerNorm, x0_dtype == bfloat16 and weight_dtype == float16 was not supported.";
  }

  if (bias.has_value()) {
    auto bias_value = bias.value();
    if (bias_value->data_type() != weight_dtype) {
      MS_EXCEPTION(TypeError) << "For DropoutAddLayerNorm, the dtype of 'bias' should be same as 'weight', but got 'bias' "
                              << "with dtype [" << bias_value->data_type() << "], and 'weight' with dtype ["
                              << weight_dtype << "]";
    }
    if (bias_value->shape() != weight->shape()) {
      MS_EXCEPTION(ValueError) << "For DropoutAddLayerNorm, the shape of 'bias' should be same as 'weight', but got "
                               << "'bias' with shape [" << bias_value->shape() << "], and 'weight' with shape ["
                               << weight->shape() << "]";
    }
  }

  if (residual.has_value()) {
    auto residual_value = residual.value();
    if (residual_value->shape() != x0->shape()) {
      MS_EXCEPTION(ValueError) << "For DropoutAddLayerNorm, the shape of 'residual' should be same as 'x0', but got "
                               << "'residual' with shape [" << x0->shape() << "], and 'x0' with shape ["
                               << weight->shape() << "]";
    }
  }

  if (rowscale.has_value()) {
    auto rowscale_value = rowscale.value();
    if (rowscale_value->shape().size() != x0->shape().size() - 1) {
      MS_EXCEPTION(ValueError) << "For DropoutAddLayerNorm, the 'rowscale.dims' should be 'x0.dims - 1', but got "
                               << "'rowscale' with dims [" << rowscale_value->shape().size() << "], and 'x0' with dims ["
                               << x0->shape().size() << "]";
    }
    if (rowscale_value->data_type() != x0_dtype) {
      MS_EXCEPTION(TypeError) << "For DropoutAddLayerNorm, the dtype of 'rowscale' should be same as 'x0', but got 'rowscale' "
                              << "with dtype [" << rowscale_value->data_type() << "], and 'x0' with dtype ["
                              << x0_dtype << "]";
    }
  }

  if (layerscale.has_value()) {
    auto layerscale_value = layerscale.value();
    // MS_LOG(WARNING) << "WZB Debug layerscale_value->shape()[0] is " << layerscale_value->shape()[0]
    //                         << " x0->shape()[-1] is " << x0->shape()[-1];
    if (layerscale_value->shape()[0] != x0->shape()[x0->shape().size() - 1]) {
      MS_EXCEPTION(ValueError) << "For DropoutAddLayerNorm, the 'layerscale.shape[0]' should equal to 'x0.shape[-1]', but got "
                               << "'layerscale' with shape [" << layerscale_value->shape() << "], and 'x0' with sahpe ["
                               << x0->shape() << "]";
    }
    if (layerscale_value->data_type() != x0_dtype) {
      MS_EXCEPTION(TypeError) << "For DropoutAddLayerNorm, the dtype of 'layerscale' should be same as 'x0', but got 'layerscale' "
                              << "with dtype [" << layerscale_value->data_type() << "], and 'x0' with dtype ["
                              << x0_dtype << "]";
    }
  }

  auto p = GetValue<float>(dropout_p_imm);
  if (p < 0.0 || p > 1.0) {
    MS_EXCEPTION(ValueError) << "For DropoutAddLayerNorm, the value of 'dropout_p' should be in [0, 1], but got " << p;
  }

  auto epsilon = GetValue<float>(epsilon_imm);
  if (epsilon < 0.0) {
    MS_EXCEPTION(ValueError) << "For DropoutAddLayerNorm, the value of 'epsilon' should be greater than or equal to 0, but got "
                             << epsilon;
  }

  auto hidden_size = weight->ElementsNum();
  if ((hidden_size % 8 != 0) || (hidden_size > 8192)) {
    MS_EXCEPTION(ValueError) << "For DropoutAddLayerNorm, the value of 'hidden_size' should be divisible by 8 and less than "
                             << "8192, but got " << hidden_size;
  }
}
}  // namespace

std::vector<tensor::BaseTensorPtr> DropoutAddLayerNormCustomize(
  const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &x0, const BaseTensorPtr &weight, const BaseTensorPtr &seed,
  const BaseTensorPtr &offset, const std::optional<BaseTensorPtr> &residual, const std::optional<BaseTensorPtr> &bias,
  const std::optional<BaseTensorPtr> &rowscale, const std::optional<BaseTensorPtr> &layerscale,
  const FP32ImmPtr &dropout_p_imm, const FP32ImmPtr &epsilon_imm, const BoolImmPtr &prenorm_imm,
  const BoolImmPtr &residual_in_fp32_imm, const BoolImmPtr &return_dropout_mask_imm) {
  // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize start";
  CheckDropoutAddLayerNorm(x0, weight, residual, bias, rowscale, layerscale, dropout_p_imm, epsilon_imm);

  // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 1";
  BaseTensorPtr residual_value = residual.has_value() ? residual.value() : nullptr;
  BaseTensorPtr bias_value = bias.has_value() ? bias.value() : nullptr;
  BaseTensorPtr rowscale_value = rowscale.has_value() ? rowscale.value() : nullptr;
  BaseTensorPtr layerscale_value = layerscale.has_value() ? layerscale.value() : nullptr;
  auto dropout_p = GetValue<float>(dropout_p_imm);
  auto prenorm = GetValue<bool>(prenorm_imm);
  auto residual_in_fp32 = GetValue<bool>(residual_in_fp32_imm);
  auto return_dropout_mask = GetValue<bool>(return_dropout_mask_imm);

  const auto &fp32 = kNumberTypeFloat32;
  const auto &x0_dtype = x0->data_type();
  const auto &residual_dtype = residual.has_value() ?
                        residual.value()->data_type() :
                        (residual_in_fp32 ? fp32 : x0_dtype);
  const auto &fp32_imm = std::make_shared<Int64Imm>(static_cast<int64_t>(fp32));
  const auto &x0_dtype_imm = std::make_shared<Int64Imm>(static_cast<int64_t>(x0_dtype));
  const auto &residual_dtype_imm = std::make_shared<Int64Imm>(static_cast<int64_t>(residual_dtype));

  // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 2";
  const auto x0_fp32 = (x0_dtype == fp32) ? x0 : cast(x0, fp32_imm);
  // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 3";
  const auto weight_fp32 = (weight->data_type() == fp32) ? weight : cast(weight, fp32_imm);
  // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 4";
  if (residual.has_value()) {
    residual_value = (residual_value->data_type() == fp32) ? residual_value : cast(residual_value, fp32_imm);
  }
  // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 5";
  if (bias.has_value()) {
    bias_value = (bias_value->data_type() == fp32) ? bias_value : cast(bias_value, fp32_imm);
  }

  // Calculate scaled_x0
  auto scaled_x0 = x0_fp32;
  const auto &scaled_x0_shape = scaled_x0->shape();
  int64_t batch = scaled_x0_shape[0];
  int64_t seq = scaled_x0_shape[1];
  int64_t hidden = scaled_x0_shape[2];

  // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 6";
  if (rowscale.has_value()) {
    std::vector<int64_t> rowscale_shape = {batch, seq, 1};
    rowscale_value = (rowscale_value->data_type() == fp32) ? rowscale_value : cast(rowscale_value, fp32_imm);
    rowscale_value = view(rowscale_value, MakeValueTuple(rowscale_shape));
    scaled_x0 = mul(scaled_x0, rowscale_value);
  }
  // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 7";
  if (layerscale.has_value()) {
    std::vector<int64_t> rowscale_shape = {1, 1, hidden};
    layerscale_value = (layerscale_value->data_type() == fp32) ? layerscale_value : cast(layerscale_value, fp32_imm);
    layerscale_value = view(layerscale_value, MakeValueTuple(rowscale_shape));
    scaled_x0 = mul(scaled_x0, layerscale_value);
  }
  const auto &scaled_x0_dtype_imm = std::make_shared<Int64Imm>(static_cast<int64_t>(scaled_x0->data_type()));

  // Droput
  BaseTensorPtr dropout_result;
  BaseTensorPtr mask;
  bool train = dropout_p == 0.0 ? false : true;
  auto bool_imm = std::make_shared<Int64Imm>(static_cast<int64_t>(kNumberTypeBool));
  // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 8";
  if (train) {
    // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 9";
    double p1m = 1. - dropout_p;
    double scale = p1m == 0 ? 0. : 1. / p1m;
    auto p1m_imm = std::make_shared<FP32Imm>(p1m);
    auto device_imm = std::make_shared<Int64Imm>(0);
    // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 10";
    mask = empty_like(scaled_x0, bool_imm, device_imm);
    // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 11";
    mask = inplace_bernoulli_scalar(mask, p1m_imm, seed, offset);
    // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 12";
    dropout_result = mul(scaled_x0, mask);
    // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 13";
    dropout_result = inplace_muls(dropout_result, MakeValue(scale)->cast<ScalarPtr>());
    // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 14";
  } else {
    // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 15";
    mask = ones_like_ext(scaled_x0, bool_imm);
    // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 16";
    dropout_result = scaled_x0;
  }

  // Droput + Add
  // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 17";
  auto alpha = std::make_shared<FP32Imm>(1.0);
  BaseTensorPtr pre_norm = residual.has_value() ? add_ext(dropout_result, residual_value, alpha) : dropout_result;

  // Droput + Add + LayerNorm
  // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 18";
  std::vector<int64_t> normalized_shape = {hidden};
  auto native_layer_norm_output = layer_norm_ext(pre_norm, MakeValueTuple(normalized_shape), weight_fp32, bias_value, epsilon_imm);
  BaseTensorPtr norm_result = std::get<0>(native_layer_norm_output);

  // Update outputs
  // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 19";
  std::vector<tensor::BaseTensorPtr> outputs = {nullptr, nullptr, nullptr};
  norm_result = (norm_result->data_type() == x0_dtype) ? norm_result : cast(norm_result, x0_dtype_imm);
  outputs[0] = norm_result;
  if (prenorm) {
    // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 20";
    auto pre_norm_result = (pre_norm->data_type() == residual_dtype) ? pre_norm : cast(pre_norm, residual_dtype_imm);
    outputs[1] = pre_norm_result;
  }
  if (return_dropout_mask) {
    // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize debug 21";
    outputs[2] = mask;
  }
  op->set_outputs(outputs);
  // MS_LOG(WARNING) << "WZB Debug: DropoutAddLayerNormCustomize end";
  return outputs;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
