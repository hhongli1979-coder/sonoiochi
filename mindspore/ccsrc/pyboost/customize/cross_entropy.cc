// /**
//  * Copyright 2025 Huawei Technologies Co., Ltd
//  *
//  * Licensed under the Apache License, Version 2.0 (the "License");
//  * you may not use this file except in compliance with the License.
//  * You may obtain a copy of the License at
//  *
//  * http://www.apache.org/licenses/LICENSE-2.0
//  *
//  * Unless required by applicable law or agreed to in writing, software
//  * distributed under the License is distributed on an "AS IS" BASIS,
//  * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  * See the License for the specific language governing permissions and
//  * limitations under the License.
//  */

// #include "mindspore/ccsrc/pyboost/customize/pixel_shuffle.h"

// #include <algorithm>
// #include <cstdint>
// #include <iterator>
// #include <memory>
// #include <vector>

// #include "mindspore/ops/ops_utils/op_constants.h"
// #include "mindspore/ccsrc/pyboost/pyboost_utils.h"
// #include "mindspore/ccsrc/pyboost/functions/auto_generate/functions.h"

// namespace mindspore {
// namespace kernel {
// namespace pyboost {
// namespace {
// template <typename T>
// ValueTuplePtr MakeValueTuple(const std::vector<T> &values) {
//   std::vector<ValuePtr> elements;
//   std::transform(values.begin(), values.end(), std::back_inserter(elements), MakeValue<T>);
//   return std::make_shared<ValueTuple>(elements);
// }

// void CheckCrossEntropyShapes(const BaseTensorPtr &input,
//                                 const BaseTensorPtr &target, const std::optional<BaseTensorPtr> &weight,
//                                 const FP32ImmPtr &label_smoothing) {
//   // // Check input and target are tensors
//   // if (!input->isa<tensor::Tensor>() || !target->isa<tensor::Tensor>()) {
//   //   MS_LOG(EXCEPTION) << "For cross_entropy, input and target must be Tensor.";
//   // }

//   // // Check weight if provided
//   // if (weight != nullptr && !weight->isa<tensor::Tensor>()) {
//   //   MS_LOG(EXCEPTION) << "For cross_entropy, weight must be Tensor or None.";
//   // }

//   // Check label_smoothing
//   const auto label_smoothing_value = GetValue<float>(label_smoothing);
//   if (label_smoothing_value < 0.0f || label_smoothing_value > 1.0f) {
//     MS_LOG(EXCEPTION) << "For cross_entropy, label_smoothing must be in [0, 1].";
//   }

//   // Check input shape
//   const auto &input_shape = input->shape();
//   if (input_shape.empty() || input_shape[0] == 0) {
//     MS_LOG(EXCEPTION) << "For cross_entropy, input cannot be 0-dimensional or have shape[0] == 0.";
//   }
// }


// BaseTensorPtr CrossEntropyWithProbabilities(const BaseTensorPtr &input, const BaseTensorPtr &target,
//                                             const BaseTensorPtr &weight, const Int64ImmPtr &reduction,
//                                             const FP32ImmPtr &label_smoothing, int64_t class_dim, int64_t n_classes) {
//   // 1. Check shape
//   if (input->shape() != target->shape()) {
//     MS_LOG(EXCEPTION) << "For cross_entropy with probabilities, input and target must have the same shape.";
//   }

//   // 2. Apply label smoothing if needed
//   BaseTensorPtr smoothed_target = target;
//   const auto label_smoothing_value = GetValue<float>(label_smoothing);
//   if (label_smoothing_value > 0.0f) {
//     float one_minus_epsilon = 1.0f - label_smoothing_value;
//     float epsilon_div_nc = label_smoothing_value / static_cast<float>(n_classes);
//     // smoothed_target = target * (1 - ε) + ε / n_classes
//     smoothed_target = add(mul(target, std::make_shared<FP32Imm>(one_minus_epsilon)), std::make_shared<FP32Imm>(epsilon_div_nc));
//   }

//   // 3. Calculate element-wise loss = input * smoothed_target
//   auto loss = mul(input, smoothed_target);

//   // 4. Apply weight if provided
//   if (weight != nullptr) {
//     auto weight_tensor = weight;
//     auto loss_shape = loss->shape();
//     size_t input_dim = input->shape().size();

//     // Reshape loss and weight for broadcasting
//     if (input_dim > 2) {
//       std::vector<int64_t> new_loss_shape(loss_shape.begin(), loss_shape.begin() + 2);
//       new_loss_shape.push_back(-1);  // flatten rest
//       loss = view(loss, MakeValueTuple(new_loss_shape));

//       // reshape weight to (1, -1, 1)
//       std::vector<int64_t> weight_shape = {1, static_cast<int64_t>(weight_tensor->shape()[0]), 1};
//       weight_tensor = view(weight_tensor, MakeValueTuple(weight_shape));
//     }

//     loss = mul(loss, weight_tensor);
//     loss = view(loss, MakeValueTuple(loss_shape));
//   }

//   // 5. Apply reduction
//   auto reduction_imm = static_cast<Reduction>(GetValue<int64_t>(reduction));
//   if (reduction_imm == Reduction::MEAN) {
//     return neg(div(sum_ext(loss), MakeValue(static_cast<float>(input->size() / n_classes))));
//   }

//   if (reduction_imm == Reduction::REDUCTION_SUM) {
//     return neg(sum_ext(loss));
//   }

//   if (reduction_imm == Reduction::NONE) {
//     return neg(sum_ext(loss, MakeValueTuple({class_dim}), MakeValue(false)));
//   }

//   // 6. Fallback
//   MS_LOG(EXCEPTION) << "For cross_entropy, invalid reduction value: " << reduction_str;
// }

// }  // namespace
// tensor::BaseTensorPtr CrossEntropyCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input,
//                                 const BaseTensorPtr &target, const std::optional<BaseTensorPtr> &weight,
//                                 const Int64ImmPtr &reduction, const Int64ImmPtr &ignore_index,
//                                 const FP32ImmPtr &label_smoothing) {
//   const auto &input_shape = input->shape();
//   const auto input_rank = input_shape.size();
//   CheckCrossEntropyShapes(input, target, weight, label_smoothing);

//   int64_t class_dim = (input_rank == 1) ? 0 : 1;
//   int64_t n_classes = input_shape[class_dim];
//   const auto class_dim_imm = std::make_shared<Int64Imm>(class_dim);
//   const auto input_dtype_imm = std::make_shared<Int64Imm>(input->data_type());

//   // Apply log_softmax to the input
//   const auto input_log_softmax = log_softmax_ext(input, class_dim_imm, input_dtype_imm);
//   tensor::BaseTensorPtr final_out;
//   auto target_dtype_id = target->data_type();
//   if ((target_dtype_id == kNumberTypeInt64) && (input_rank == 2)) {
//     final_out = cross_entropy_loss(input, target, weight, redunction, ignore_index, label_smoothing);
//   } else if (target_dtype_id == kNumberTypeFloat16 || target_dtype_id == kNumberTypeFloat32 || target_dtype_id == kNumberTypeFloat64 ||
//         target_dtype_id == kNumberTypeBFloat16) {
//     final_out =  CrossEntropyWithProbabilities(input_log_softmax, target, weight, reduction,
//                                          label_smoothing, class_dim, n_classes);
//   } else {
//     final_out =  CrossEntropyWithClassIndices(input_log_softmax, target, weight, ignore_index, reduction,
//                                         label_smoothing, class_dim, n_classes);
//   }
//   op->set_outputs({final_out});
//   return op->output(0);
// }
// }  // namespace pyboost
// }  // namespace kernel
// }  // namespace mindspore
