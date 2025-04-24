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

#include "mindspore/ccsrc/frontend/operator/meta_dsl/func_op/pixel_shuffle.h"
#include "ir/dtype/type.h"
#include "utils/shape_utils.h"
#include "utils/core_op_utils.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/ops_utils/op_constants.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"

namespace mindspore::prim {
void CheckCrossEntropyInputs(const PrimitivePtr &primitive, const AbstractBasePtrList &input_args) {
  const auto &input_shape = input_args[kIndex0]->GetShape()->GetShapeVector();
  if (input_shape.size() == kIndex0 || input_shape[0] == 0) {
    MS_EXCEPTION(ValueError) << "For CrossEntropy, 'input' does not support 0-dim and shape[0], but got shape: "
                             << input_shape;
  }

  auto reduction_opt = GetScalarValue<int64_t>(input_args[kIndex4]->GetValue());
  if (!reduction_opt.has_value()) {
    MS_LOG(ERROR) << "CrossEntropy kbk got dynamic reduction.";
    return;
  }

  auto label_smoothing_opt = GetScalarValue<float>(input_args[kIndex5]->GetValue());
  if (!label_smoothing_opt.has_value()) {
    return;
  }
  auto label_smoothing = label_smoothing_opt.value();
  if (label_smoothing < 0.f || label_smoothing > 1.f) {
    MS_EXCEPTION(ValueError) << "For CrossEntropy, 'label_smoothing' is expected to be in range [0.0, 1.0], but got: "
                             << label_smoothing;
  }
  auto target_type = input_args[kIndex1]->GetType();
  auto target_type_id = target_type->cast<TensorTypePtr>()->element()->type_id();
  bool is_float_target = std::any_of(common_float_type_ids.begin(), common_float_type_ids.end(),
                                     [&target_type_id](const TypeId &type_id) { return target_type_id == type_id; });
  (void)primitive->AddAttr("is_float_target", MakeValue(is_float_target));
}

BeginFunction(CrossEntropy, input, target, weight, ignore_index, reduction, label_smoothing) {
  // Raise error if label_smoothing is invalid.
  auto invalid_label_smoothing = [&]() {
    Return(Raise("ValueError", "For 'CrossEntropy', 'label_smoothing' is expected to be in range [0.0, 1.0]."));
  };
  // Raise error if input shape is invalid.
  auto invalid_input_shape = [&]() {
    Return(Raise("ValueError", "For CrossEntropy, 'input' does not support 0-dim and shape[0]."));
  };

  auto input_shape = Shape(input);
  auto input_rank = Rank(input);
  auto first_dim = GetItem(input_shape, Value(0));

  auto class_dim = Equal(input_rank, Value(0)) ? Value(0) : Value(1);
  auto n_classes = GetItem(input_shape, class_dim);
  // LogSoftmaxExt后面是否需要dtype?
  auto log_softmax_input = Call(Prim(LogSoftmaxExt), input, class_dim);
  // DTypeId 需要从dropout里面获取 83385
  auto input_dtype = DTypeId(input);
  auto target_dtype = DTypeId(target);

  auto cond_aclnn = And(Equal(target_dtype, kNumberTypeInt64), Equal(input_rank, Value(2)));
  auto cond_probabilities = NewValueNode(std::make_shared<BoolImm>(prim_->GetAttr("is_float_target")));

  auto invalid_shape_branch_probabilities = [&]() {
    Return(
      Raise("ValueError",
            "For 'CrossEntropy', when target is probabilities, 'input' shape should be the same as 'target' shape."));
  };

  auto probabilities_impl =
    [&]() {
      // Check input and target shape match
      auto input_shape = Shape(input);
      auto target_shape = Shape(target);
      auto is_shape_equal = Equal(input_shape, target_shape);
      auto raise_shape_error = [&]() {
        Return(Raise("ValueError",
                     "For cross_entropy that target is probabilities, input shape should equal to target shape."));
      };
      If(is_shape_equal, [&]() {}, raise_shape_error, (input, target, weight));

      // Handle label smoothing
      auto smoothed_target = [&]() {
        auto one_minus_label_smoothing = Call(Prim(ScalarSub), Value<float>(1.0), label_smoothing);
        auto scale_target = Call(Prim(Mul), target, one_minus_label_smoothing);
        auto smoothing_value = Call(Prim(RealDiv), label_smoothing, n_classes);
        auto smoothing_tensor = Call(Prim(Fill), DTypeId(input), Shape(target), smoothing_value);
        return Call(Prim(Add), scale_target, smoothing_tensor);
      };
      auto use_original_target = [&]() { Return(target); };
      auto is_label_smoothing_positive = Greater(label_smoothing, Value<float>(0.0));
      auto final_target =
        If(is_label_smoothing_positive, smoothed_target, use_original_target, (target, label_smoothing, n_classes));

      // Compute element-wise product
      auto loss = Call(Prim(Mul), input, final_target);

      // Handle optional weight
      auto has_weight = IsNotNone(weight);
      auto apply_weight = [&]() {
        auto loss_shape = Shape(loss);
        auto input_rank = Rank(input);
        auto greater_than_2d = Greater(input_rank, Value(2));
        auto view_and_apply = [&]() {
          // reshape loss to (N, C, -1)
          auto first_two_dims = Call(Prim(SequenceSlice), loss_shape, Value(0), Value(2), Value(1));
          auto minus_one = MakeTuple(Value(-1));
          auto new_shape = Call(Prim(SequenceAdd), first_two_dims, minus_one);
          auto reshaped_loss = Call(Prim(Reshape), loss, new_shape);
          auto reshaped_weight = Call(Prim(Reshape), weight, MakeTuple(Value(1), Value(-1), Value(1)));
          auto weighted = Call(Prim(Mul), reshaped_loss, reshaped_weight);
          return Call(Prim(Reshape), weighted, loss_shape);
        };
        auto no_reshape = [&]() { return Call(Prim(Mul), loss, weight); };
        return If(greater_than_2d, view_and_apply, no_reshape, (loss, weight));
      };
      loss = If(has_weight, apply_weight, [&]() { Return(loss); }, (loss, weight));

      // Handle reduction
      auto reduce_none = [&]() { return Call(Prim(Neg), Call(Prim(ReduceSum), loss, class_dim)); };
      auto reduce_sum = [&]() { return Call(Prim(Neg), Call(Prim(Sum), loss)); };
      auto reduce_mean = [&]() {
        auto loss_sum = Call(Prim(Sum), loss);
        auto input_size = Size(input);
        auto n_classes_val = n_classes;
        auto divisor = Call(Prim(RealDiv), input_size, n_classes_val);
        return Call(Prim(Neg), Call(Prim(RealDiv), loss_sum, divisor));
      };

      auto raise_reduction_error = [&]() {
        Return(Raise("ValueError", "reduction value is not valid. Supported: 'none', 'sum', 'mean'"));
      };

      auto eq_none = Equal(reduction, String("none"));
      auto eq_sum = Equal(reduction, String("sum"));
      auto eq_mean = Equal(reduction, String("mean"));

      auto result = If({{eq_none, reduce_none}, {eq_sum, reduce_sum}, {eq_mean, reduce_mean}}, raise_reduction_error);
      Return(result);
    }

  ////////////////////////indices////////////////

  auto class_indices_impl =
    [&]() {
      auto nllloss_nd_impl = [&]() {
        auto input_dim = Rank(input);
        auto input_shape = Shape(input);
        auto class_dim = If(Equal(input_dim, Value(1)), [&]() { Return(Value(0)); }, [&]() { Return(Value(1)); }, ());

        auto n_classes = TupleGetItem(input_shape, class_dim);

        // weight = ones(n_classes, input.dtype) if weight is None
        If(
          IsNone(weight),
          [&]() {
            weight = Call(Prim(Ones), n_classes, DTypeId(input));
            Return();
          },
          [&]() { Return(); }, (n_classes, input));

        // if input_dim < 1 -> raise
        If(
          Less(input_dim, Value(1)), [&]() { Return(Raise("ValueError", "input dim should be >= 1")); },
          [&]() { Return(); }, (input_dim));

        // Check shape agreement if dim != 1
        If(
          And(NotEqual(input_dim, Value(1)),
              NotEqual(TupleGetItem(input_shape, Value(0)), TupleGetItem(Shape(target), Value(0)))),
          [&]() {
            auto bsz_input = TupleGetItem(input_shape, Value(0));
            auto bsz_target = TupleGetItem(Shape(target), Value(0));
            Return(Raise("ValueError", "input batch_size and target batch_size mismatch"));
          },
          [&]() { Return(); }, (input, target));

        // For dim == 1 or 2: nllloss_impl
        auto handle_dim_1_2 = [&]() {
          auto out = Call(Prim("NLLLossImpl"), input, target, weight, reduction, ignore_index);
          Return(TupleGetItem(out, Value(0)));
        };

        // For dim == 4: nllloss_2d_op
        auto handle_dim_4 = [&]() {
          auto out = Call(Prim("NLLLoss2DExt"), input, target, weight, reduction, ignore_index);
          Return(TupleGetItem(out, Value(0)));
        };

        // For dim == 3 or > 4
        auto handle_general = [&]() {
          auto n = TupleGetItem(input_shape, Value(0));
          auto c = TupleGetItem(input_shape, Value(1));
          auto out_size = Call(Prim("MakeTuple"), n);
          for (size_t i = 2; i < input_shape.size(); ++i) {
            out_size = Call(Prim("TupleAdd"), out_size, TupleGetItem(input_shape, Value(static_cast<int64_t>(i))));
          }

          auto input_size = Prod(input_shape);  // pseudo-code for total elements
          auto zero_tensor = ZerosLike(input_size);

          auto reshape_input = [&]() {
            auto new_shape = MakeTuple(n, c, Value(1), Value(-1));
            input = Call(Prim("Reshape"), input, new_shape);
            Return();
          };

          auto reshape_input_zero = [&]() {
            auto new_shape = MakeTuple(n, c, Value(0), Value(0));
            input = Call(Prim("Reshape"), input, new_shape);
            Return();
          };

          If(Greater(input_size, Value(0)), reshape_input, reshape_input_zero, (input_shape));

          auto target_size = Prod(Shape(target));

          auto reshape_target = [&]() {
            auto new_shape = MakeTuple(n, Value(1), Value(-1));
            target = Call(Prim("Reshape"), target, new_shape);
            Return();
          };

          auto reshape_target_zero = [&]() {
            auto new_shape = MakeTuple(n, Value(0), Value(0));
            target = Call(Prim("Reshape"), target, new_shape);
            Return();
          };

          If(Greater(target_size, Value(0)), reshape_target, reshape_target_zero, (target));

          // call nllloss_2d_op
          auto out = Call(Prim("NLLLoss2DExt"), input, target, weight, reduction, ignore_index);
          auto result = TupleGetItem(out, Value(0));

          If(
            NotEqual(reduction, String("none")), [&]() { Return(result); },
            [&]() {
              auto reshaped = Call(Prim("Reshape"), result, out_size);
              Return(reshaped);
            },
            (result, out_size));
        };

        If(
          Or(Equal(input_dim, Value(1)), Equal(input_dim, Value(2))), handle_dim_1_2,
          [&]() {
            If(Equal(input_dim, Value(4)), handle_dim_4, handle_general,
               (input, target, weight, reduction, ignore_index));
          },
          (input_dim));
      } 
      auto nllloss = nllloss_nd_impl;

      // If no label smoothing, return base loss directly
      auto no_smoothing = [&]() { Return(nllloss); };

      auto smoothing_applied = [&]() {
        NodePtr smooth_loss;
        auto input_dtype = DTypeId(input);
        auto ori_shape = Shape(input);

        // Handle weight is not None
        auto weighted_smooth = [&]() {
          auto input_ = input;
          auto weight_ = weight;
          auto input_rank = Rank(input);

          // if input.ndim > 2
          auto reshaped_input = [&]() {
            auto prefix = Call(Prim(SequenceSlice), ori_shape, Value(0), Value(2), Value(1));
            auto neg1 = Value(std::vector<int64_t>{-1});
            auto new_shape = Call(Prim(SequenceAdd), prefix, neg1);
            input_ = Call(Prim(Reshape), input, new_shape);
            auto reshaped_weight = Call(Prim(Reshape), weight, Value(std::vector<int64_t>{1, -1, 1}));
            weight_ = reshaped_weight;
            Return();
          };
          auto check_reshape = Greater(input_rank, Value(2));
          If(check_reshape, reshaped_input, (input, weight, ori_shape));

          auto loss = Call(Prim(Mul), input_, weight_);
          loss = Call(Prim(Reshape), loss, ori_shape);
          smooth_loss = Neg(Call(Prim(ReduceSum), loss, Value(std::vector<int64_t>{class_dim})));
          Return();
        };

        // Handle weight is None
        auto unweighted_smooth = [&]() {
          smooth_loss = Neg(Call(Prim(ReduceSum), input, Value(std::vector<int64_t>{class_dim})));
          Return();
        };

        If(IsNotNone(weight), weighted_smooth, unweighted_smooth, (input, weight, ori_shape, class_dim));

        // Handle ignore mask
        auto ignore_mask = Equal(target, ignore_index);
        smooth_loss = Call(Prim(MaskedFill), smooth_loss, ignore_mask, Value(0));

        NodePtr ret;

        auto reduction_mean = [&]() {
          auto true_mask = LogicalNot(ignore_mask);
          NodePtr weight_sum;

          auto weighted_sum = [&]() {
            auto selected = Call(Prim(MaskedSelect), target, true_mask);
            auto flat_selected = Call(Prim(Flatten), selected);
            auto gathered = Call(Prim(Gather), weight, flat_selected, Value(0));
            weight_sum = Call(Prim(ReduceSum), gathered);
            Return();
          };

          auto unweighted_sum = [&]() {
            weight_sum = Call(Prim(ReduceSum), true_mask);
            Return();
          };

          If(IsNotNone(weight), weighted_sum, unweighted_sum, (weight, target, true_mask));

          auto sum_loss = Call(Prim(ReduceSum), smooth_loss);
          auto weight_zero = Equal(weight_sum, Value(0));

          auto sum_only = [&]() {
            ret = sum_loss;
            Return();
          };

          auto sum_div = [&]() {
            ret = Div(sum_loss, weight_sum);
            Return();
          };

          If(weight_zero, sum_only, sum_div, (sum_loss, weight_sum));
          Return();
        };

        auto reduction_sum = [&]() {
          ret = Call(Prim(ReduceSum), smooth_loss);
          Return();
        };

        auto reduction_none = [&]() {
          ret = smooth_loss;
          Return();
        };

        auto raise_reduction_error = [&]() {
          Return(Raise("ValueError", "reduction value is not valid. Supported: 'none', 'sum', 'mean'"));
        };

        auto is_mean = Equal(reduction, String("mean"));
        auto is_sum = Equal(reduction, String("sum"));
        auto is_none = Equal(reduction, String("none"));

        ret =
          If({{is_mean, reduction_mean}, {is_sum, reduction_sum}, {is_none, reduction_none}}, raise_reduction_error);

        // Final result with label smoothing blending
        auto one_minus_smooth = Sub(Value(1.0), label_smoothing);
        auto smooth_factor = Div(label_smoothing, n_classes);
        auto result = Add(Mul(one_minus_smooth, nllloss), Mul(ret, smooth_factor));
        Return(result);
      };

      auto apply_smoothing = Greater(label_smoothing, Value(0.0));
      Return(If(apply_smoothing, smoothing_applied, no_smoothing,
                (input, target, weight, ignore_index, reduction, label_smoothing, class_dim, n_classes)));
    }

  auto branch_aclnn = Call(Prim(CrossEntropyLoss), input, target, weight, ignore_index, reduction, label_smoothing);
  auto branch_probabilities = probabilities_impl;
  auto branch_class_indices = class_indices_impl;

  auto final_out = If({{cond_aclnn, branch_aclnn}, {cond_probabilities, branch_probabilities}}, branch_class_indices);
  Return(final_out);
}
EndFunction(CrossEntropy)
}  // namespace mindspore::prim
