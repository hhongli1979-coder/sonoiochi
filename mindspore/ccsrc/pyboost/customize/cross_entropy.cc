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

#include "mindspore/ccsrc/pyboost/customize/pixel_shuffle.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <vector>

#include "mindspore/ops/ops_utils/op_constants.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "mindspore/ccsrc/pyboost/functions/auto_generate/functions.h"
#include "mindapi/base/types.h"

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

int64_t GetElementSize(const BaseTensorPtr &tensor) {
  ShapeVector shape = tensor->shape();
  return std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int64_t>());
}


auto False = std::make_shared<BoolImm>(false);
auto True = std::make_shared<BoolImm>(true);
auto None = std::nullopt;
auto Zero = std::make_shared<Int64Imm>(0);
auto One = std::make_shared<Int64Imm>(1);
auto NegOne = std::make_shared<Int64Imm>(-1);

void CheckCrossEntropyShapes(const BaseTensorPtr &input, const BaseTensorPtr &target,
                             const std::optional<BaseTensorPtr> &weight, const FP32ImmPtr &label_smoothing) {

  const auto label_smoothing_value = GetValue<float>(label_smoothing);
  if (label_smoothing_value < 0.0f || label_smoothing_value > 1.0f) {
    MS_LOG(EXCEPTION) << "For cross_entropy, label_smoothing must be in [0, 1].";
  }
  const auto &input_shape = input->shape();
  if (input_shape.empty() || input_shape[0] == 0) {
    MS_LOG(EXCEPTION) << "For cross_entropy, input cannot be 0-dimensional or have shape[0] == 0.";
  }
}

BaseTensorPtr CrossEntropyWithProbabilities(const BaseTensorPtr &input, const BaseTensorPtr &target,
                                            const std::optional<BaseTensorPtr> &weight, const Int64ImmPtr &reduction,
                                            const FP32ImmPtr &label_smoothing, int64_t class_dim, int64_t n_classes) {
  if (input->shape() != target->shape()) {
    MS_LOG(EXCEPTION) << "For cross_entropy with probabilities, input and target must have the same shape.";
  }

  BaseTensorPtr smoothed_target = target;
  const auto label_smoothing_value = GetValue<float>(label_smoothing);
  if (label_smoothing_value > 0.0f) {
    float one_minus_epsilon = 1.0f - label_smoothing_value;
    float epsilon_div_nc = label_smoothing_value / static_cast<float>(n_classes);
    smoothed_target =
      add(muls(target, std::make_shared<FP32Imm>(one_minus_epsilon)), MakeValue<float>(epsilon_div_nc)->cast<BaseTensorPtr>());
  }

  auto loss = mul(input, smoothed_target);

  if (weight.has_value()) {
    auto weight_tensor = weight.value();
    auto loss_shape = loss->shape();
    size_t input_dim = input->shape().size();

    if (input_dim > 2) {
      std::vector<int64_t> new_loss_shape(loss_shape.begin(), loss_shape.begin() + 2);
      new_loss_shape.push_back(-1);  // flatten rest
      loss = view(loss, MakeValueTuple(new_loss_shape));

      std::vector<int64_t> weight_shape = {1, -1, 1};
      weight_tensor = view(weight_tensor, MakeValueTuple(weight_shape));
    }

    loss = mul(loss, weight_tensor);
    loss = view(loss, MakeValueTuple(loss_shape));
  }

  auto reduction_imm = static_cast<Reduction>(GetValue<int64_t>(reduction));
  if (reduction_imm == Reduction::MEAN) {
    auto input_element_size = GetElementSize(input);
    return neg(divs(sum_ext(loss, None, False, None), std::make_shared<FP32Imm>(static_cast<float>(input_element_size / n_classes))));
  }

  if (reduction_imm == Reduction::REDUCTION_SUM) {
    return neg(sum_ext(loss, None, False, None));
  }

  if (reduction_imm == Reduction::NONE) {
    std::vector<int64_t> class_dim_vec = {class_dim};
    return neg(sum_ext(loss, MakeValueTuple(class_dim_vec), False, None));
  }

  MS_LOG(EXCEPTION) << "For cross_entropy, invalid reduction value: " << reduction_imm;
}

BaseTensorPtr NLLLossND(const BaseTensorPtr &input, const BaseTensorPtr &target,
                        const std::optional<BaseTensorPtr> &weight, const Int64ImmPtr &ignore_index,
                        const Int64ImmPtr &reduction) {
  auto input_dim = input->shape().size();
  int64_t class_dim = (input_dim == 1) ? 0 : 1;
  int64_t n_classes = input->shape()[class_dim];
  BaseTensorPtr weight_;
  if (!weight.has_value()) {
    std::vector<int64_t> n_classes_vec = {n_classes};
    weight_ = ones(MakeValueTuple(n_classes_vec), std::make_shared<Int64Imm>(input->data_type()));
  } else {
    weight_ = weight.value();
  }

  if (input_dim < 1) {
    MS_LOG(EXCEPTION) << "Input dimension must be >= 1, got " << input_dim;
  }

  if (input_dim != 1 && input->shape()[0] != target->shape()[0]) {
    MS_LOG(EXCEPTION) << "Batch size mismatch between input and target: " << input->shape()[0] << " vs "
                      << target->shape()[0];
  }

  if (input_dim == 1 || input_dim == 2) {
    return std::get<0>(nllloss(input, target, weight_, reduction, ignore_index));
  }

  if (input_dim == 4) {
    return std::get<0>(nllloss_2d(input, target, weight_, reduction, ignore_index));
  }

  int64_t n = input->shape()[0];
  int64_t c = input->shape()[1];
  std::vector<int64_t> out_shape = input->shape();
  out_shape.erase(out_shape.begin() + 1);  // Remove class dim for reshaped output

  BaseTensorPtr reshaped_input;
  if (GetElementSize(input) > 0) {
    std::vector<int64_t> shape_vec = {n, c, 1, -1};
    reshaped_input = view(input, MakeValueTuple(shape_vec));
  } else {
    std::vector<int64_t> shape_vec = {n, c, 0, 0};
    reshaped_input = view(input,  MakeValueTuple(shape_vec));
  }

  BaseTensorPtr reshaped_target;
  if (GetElementSize(target) > 0) {
    std::vector<int64_t> shape_vec = {n, 1, -1};
    reshaped_target = view(target,  MakeValueTuple(shape_vec));
  } else {
    std::vector<int64_t> shape_vec = {n, 0, 0};
    reshaped_target = view(target,  MakeValueTuple(shape_vec));
  }

  auto result = std::get<0>(nllloss_2d(reshaped_input, reshaped_target, weight_, reduction, ignore_index));
  if (GetValue<std::string>(reduction) != "none") {
    return result;
  }
  return view(result, MakeValueTuple(out_shape));
}

BaseTensorPtr CrossEntropyWithClassIndices(const BaseTensorPtr &input, const BaseTensorPtr &target,
                                           const std::optional<BaseTensorPtr> &weight,  const Int64ImmPtr &ignore_index, const Int64ImmPtr &reduction,
                                           const FP32ImmPtr &label_smoothing, int64_t class_dim, int64_t n_classes) {
  auto nllloss = NLLLossND(input, target, weight, ignore_index, reduction);

  const auto label_smoothing_value = GetValue<float>(label_smoothing);
  if (label_smoothing_value > 0.0f) {
    BaseTensorPtr smooth_loss = nullptr;

    if (weight.has_value()) {
      auto weight_ = weight.value();
      auto input_ = input;
      auto ori_shape = input->shape();
      size_t input_dim = input_->shape().size();

      if (input_dim > 2) {
        std::vector<int64_t> reshaped_input_shape(ori_shape.begin(), ori_shape.begin() + 2);
        reshaped_input_shape.push_back(-1);  // Flatten the remaining dims
        input_ = view(input_, MakeValueTuple(reshaped_input_shape));

        std::vector<int64_t> reshaped_weight_shape = {1, -1, 1};
        weight_ = view(weight_, MakeValueTuple(reshaped_weight_shape));
      }

      auto weighted_input = mul(input_, weight_);
      weighted_input = view(weighted_input, MakeValueTuple(ori_shape));
      
      smooth_loss = neg(sum_ext(weighted_input, MakeValueTuple(ShapeVector{class_dim}), False, None));
    } else {
      smooth_loss = neg(sum_ext(input, MakeValueTuple(ShapeVector{class_dim}), False, None));
    }

    auto ignore_mask = equal(target, ignore_index->cast<BaseTensorPtr>());
    smooth_loss = masked_fill(smooth_loss, ignore_mask, MakeValue<int64_t>(0)->cast<BaseTensorPtr>());

    BaseTensorPtr ret = nullptr;
    auto reduction_imm = static_cast<Reduction>(GetValue<int64_t>(reduction));

    if (reduction_imm == Reduction::MEAN) {
      auto true_mask = logical_not(ignore_mask);
      if (weight.has_value()) {
        auto masked_target = masked_select(target, true_mask);
        auto weight_indices = flatten_ext(masked_target, One, NegOne);
        auto gathered_weight = gather_d(weight.value(), Zero, weight_indices);
        auto weight_sum = sum_ext(gathered_weight, None, False, None);

        if (equal(weight_sum, MakeValue<float>(0)->cast<BaseTensorPtr>())) {
          ret = sum_ext(smooth_loss, None, False, None);
        } else {
          ret = div(sum_ext(smooth_loss, None, False, None), weight_sum);
        }
      } else {
        auto weight_sum = sum_ext(cast(true_mask, std::make_shared<Int64Imm>(input->data_type())), None, False, None);
        if (equal(weight_sum, MakeValue<float>(0)->cast<BaseTensorPtr>())) {
          ret = sum_ext(smooth_loss, None, False, None);
        } else {
          ret = div(sum_ext(smooth_loss, None, False, None), weight_sum);
        }
      }
    } else if (reduction_imm == Reduction::REDUCTION_SUM) {
      ret = sum_ext(smooth_loss, None, False, None);
    } else if (reduction_imm == Reduction::NONE) {
      ret = smooth_loss;
    } else {
      MS_LOG(EXCEPTION) << "Invalid reduction mode: " << reduction_imm;
    }

    float smooth_factor = label_smoothing_value / static_cast<float>(n_classes);
    return add(muls(nllloss, std::make_shared<FP32Imm>((1.0f - label_smoothing_value))), muls(ret, std::make_shared<FP32Imm>(smooth_factor)));
  }

  return nllloss;
}

}  // namespace
tensor::BaseTensorPtr CrossEntropyCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input,
                                            const BaseTensorPtr &target, const std::optional<BaseTensorPtr> &weight,
                                            const Int64ImmPtr &reduction, const Int64ImmPtr &ignore_index,
                                            const FP32ImmPtr &label_smoothing) {
  CheckCrossEntropyShapes(input, target, weight, label_smoothing);
  const auto &input_shape = input->shape();
  const auto input_rank = input_shape.size();
  int64_t class_dim = (input_rank == 1) ? 0 : 1;
  int64_t n_classes = input_shape[class_dim];
  const auto class_dim_imm = std::make_shared<Int64Imm>(class_dim);
  const auto input_dtype_imm = std::make_shared<Int64Imm>(input->data_type());

  // Apply log_softmax to the input
  const auto input_log_softmax = log_softmax_ext(input, class_dim_imm, input_dtype_imm);
  
  auto target_dtype_id = target->data_type();
  tensor::BaseTensorPtr final_out;
  if ((target_dtype_id == kNumberTypeInt64) && (input_rank == 2)) {
    final_out = std::get<0>(cross_entropy_loss(input, target, weight, reduction, ignore_index, label_smoothing));
  } else if (target_dtype_id == kNumberTypeFloat16 || target_dtype_id == kNumberTypeFloat32 ||
             target_dtype_id == kNumberTypeFloat64 || target_dtype_id == kNumberTypeBFloat16) {
    final_out = CrossEntropyWithProbabilities(input_log_softmax, target, weight, reduction, label_smoothing, class_dim,
                                              n_classes);
  } else {
    final_out = CrossEntropyWithClassIndices(input_log_softmax, target, weight, ignore_index, reduction,
                                             label_smoothing, class_dim, n_classes);
  }
  op->set_outputs({final_out});
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
