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

// #include "mindspore/ccsrc/frontend/operator/meta_dsl/func_op/dropout_add_layer_norm.h"
// #include "ir/dtype/type.h"
// #include "utils/shape_utils.h"
// #include "utils/core_op_utils.h"
// #include "include/api/data_type.h"
// #include "utils/check_convert_utils.h"
// #include "mindspore/ops/op_def/array_ops.h"
// #include "mindspore/ops/op_def/sequence_ops.h"
// #include "mindspore/ops/op_def/comparison_ops.h"
// #include "mindspore/ops/ops_utils/op_constants.h"
// #include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_b.h"
// #include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_d.h"
// #include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_f.h"
// #include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_l.h"
// #include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_m.h"
// #include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_o.h"
// #include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"
// #include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"
// #include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_z.h"

// namespace mindspore::prim {
// void CheckDropoutAddLayerNormInputs(const PrimitivePtr &primitive, const AbstractBasePtrList &input_args) {
//   auto p_opt = GetScalarValue<float>(input_args[kIndex1]->GetValue());
//   if (p_opt.has_value()) {
//     auto p_value = p_opt.value();
//     if (p_value < 0 || p_value > 1) {
//       MS_EXCEPTION(ValueError) << "For Dropout2d, 'p' must be in [0, 1], but got " << p_value;
//     }
//   }

//   const auto &input_shape = input_args[kIndex0]->GetShape()->GetShapeVector();
//   if (!IsDynamicRank(input_shape) && (input_shape.size() == kDim3 || input_shape.size() == kDim4)) {
//     MS_LOG(WARNING) << "For Dropout2d, " << input_shape.size() << "-D input which is not recommended. "
//                     << "Please use Dropout instead.";
//   }
// }

// BeginFunction(DropoutAddLayerNorm, x0, weight, seed, offset, residual, bias, rowscale, layerscale, dropout_p,
//               epsilon, prenorm, residual_in_fp32, return_dropout_mask) {
//   auto x0_shape = Shape(x0);
//   auto x0_dtype = DTypeId(x0);
//   const auto &x0_dtype_imm = std::make_shared<Int64Imm>(static_cast<int64_t>(x0_dtype));
//   auto fp32_dtype = kNumberTypeFloat32;
//   const auto &fp32_imm = std::make_shared<Int64Imm>(static_cast<int64_t>(fp32_dtype));

//   // Get inputs
//   auto residual_is_none = [&]() {
//     auto residual_is_fp32 = [&]() { Return(fp32_dtype); }; // 这里需要构造一个dtype节点，表示Float32，要问一下咋整
//     auto residual_is_not_fp32 = [&]() { Return(x0_dtype); };
//     Return(If(residual_in_fp32, residual_is_fp32, residual_is_not_fp32, (x0_dtype, fp32_dtype))); 
//   };
//   auto residual_is_not_none = [&]() { Return(DTypeId(residual)); };
//   auto residual_dtype = If(IsNotNone(residual), residual_is_not_none, residual_is_none, (x0_dtype, fp32_dtype));
//   const auto &residual_dtype_imm = std::make_shared<Int64Imm>(static_cast<int64_t>(residual_dtype));

//   auto x0_dtype_is_fp32 = [&]() { Return(x0); };
//   auto x0_dtype_is_not_fp32 = [&]() { Return(Call(Prim(Cast), x0, fp32_imm)); }
//   auto x0_fp32 = If(Equal(x0_dtype, fp32_dtype), x0_dtype_is_fp32, x0_dtype_is_not_fp32, (x0));

//   auto weight_dtype_is_fp32 = [&]() { Return(weight); };
//   auto weight_dtype_is_not_fp32 = [&]() { Return(Call(Prim(Cast), weight, fp32_imm)); }
//   auto weight_fp32 = If(Equal(DTypeId(weight), fp32_dtype), weight_dtype_is_fp32, weight_dtype_is_not_fp32, (weight));

//   auto residual_is_none1 = [&]() { Return(residual) };
//   auto residual_is_not_none1 = [&]() {
//     auto residual_dtype_is_fp32 = [&]() { Return(residual); };
//     auto residual_dtype_is_not_fp32 = [&]() { Return(Call(Prim(Cast), residual, fp32_imm)); }
//     Return(If(Equal(DTypeId(residual), fp32_dtype), residual_dtype_is_fp32, residual_dtype_is_not_fp32, (residual)));
//   };
//   residual = If(IsNotNone(residual), residual_is_not_none1, residual_is_none1, (residual, fp32_imm));

//   auto bias_is_none = [&]() { Return(bias); };
//   auto bias_is_not_none = [&]() {
//     auto bias_dtype_is_fp32 = [&]() { Return(bias); };
//     auto bias_dtype_is_not_fp32 = [&]() { Return(Call(Prim(Cast), bias, fp32_imm)); }
//     Return(If(Equal(DTypeId(bias), fp32_dtype), bias_dtype_is_fp32, bias_dtype_is_not_fp32, (bias)));
//   };
//   bias = If(IsNotNone(bias), bias_is_not_none, bias_is_none, (bias, fp32_imm));

//   // Calculate scaled_x0
//   auto scaled_x0 = x0_fp32;
//   auto batch = GetItem(x0_shape, Value(0));
//   auto seq = GetItem(x0_shape, Value(1));
//   auto hidden = GetItem(x0_shape, Value(2));

//   auto rowscale_is_none = [&]() { Return(scaled_x0); };
//   auto rowscale_is_not_none = [&]() {
//     auto rowscale_dtype_is_fp32 = [&]() { Return(rowscale); };
//     auto rowscale_dtype_is_not_fp32 = [&]() { Return(Call(Prim(Cast), rowscale, fp32_imm)); }
//     auto rowscale_cast = If(Equal(DTypeId(rowscale), fp32_dtype), rowscale_dtype_is_fp32, rowscale_dtype_is_not_fp32,
//                             (rowscale));
//     auto rowscale_view = Call(Prim(View), rowscale, Call(Prim(TupleConstruct), batch, seq, Value(1)));
//     Return(Call(Prim(Mul), scaled_x0, rowscale_view));
//   };
//   scaled_x0 = If(IsNotNone(rowscale), rowscale_is_not_none, rowscale_is_none, (scaled_x0, rowscale, batch, seq));

//   auto layerscale_is_none = [&]() { Return(scaled_x0); };
//   auto layerscale_is_not_none = [&]() {
//     auto layerscale_dtype_is_fp32 = [&]() { Return(layerscale); };
//     auto layerscale_dtype_is_not_fp32 = [&]() { Return(Call(Prim(Cast), layerscale, fp32_imm)); }
//     auto layerscale_cast = If(Equal(DTypeId(layerscale), fp32_dtype), layerscale_dtype_is_fp32,
//                               layerscale_dtype_is_not_fp32, (scaled_x0, layerscale, fp32_imm));
//     auto layerscale_view = Call(Prim(View), rowscale, MakeTuple({Value(1), Value(1), Value(hidden)}));
//     Return(Call(Prim(Mul), scaled_x0, layerscale_view));
//   };
//   scaled_x0 = If(IsNotNone(rowscale), layerscale_is_not_none, layerscale_is_none, (scaled_x0, layerscale, hidden));

//   // Droput
//   auto is_train = [&]() {
//     auto dropout_p1m = ScalarSub(Value(1.0), dropout_p)// 如何创建一个double类型的value_node
//     auto scale = If(Equal(dropout_p1m, Value(0.0)), Value(0.0), ScalarFloorDiv(Value(1.0), dropout_p1m), ());
//     auto mask_empty = Call(Prim(EmptyLike), scaled_x0, fp32_imm);
//     auto mask_bernoulli = Call(Prim(InplaceBernoulliScalar), mask_empty, dropout_p1m, seed, offset); // seed和offset传什么？
//     auto mask_result = Call(Prim(InplaceMuls), Call(Prim(Mul), scaled_x0, mask_bernoulli), scale);
//     Return(Tuple(mask_bernoulli, mask_result));
//   };
//   auto is_not_train = [&]() {
//     auto mask_ones = Call(Prim(OnesLike), scaled_x0, fp32_imm);
//     auto mask_result = scaled_x0;
//     Return(Tuple(mask_ones, mask_result));
//   };
//   auto mask_and_dropout_result = If(NotEqual(dropout_p, Value(0.0)), is_train, is_not_train, (scaled_x0, fp32_imm, dropout_p, seed, offset));
//   auto mask = GetItem(mask_and_dropout_result, Value(0));
//   auto dropout_result = GetItem(mask_and_dropout_result, Value(1));

//   // Droput + Add
//   auto residual_is_none2 = [&]() { Return(dropout_result); };
//   auto residual_is_not_none2 = [&]() { Return(Call(Prim(AddExt), dropout_result, residual, Value(1.0)));
//   auto pre_norm = If(IsNotNone(residual), residual_is_not_none2, residual_is_none2, (dropout_result, residual));

//   // Droput + Add + LayerNorm
//   auto native_layer_norm_output = Call(Prim(LayerNormExt), pre_norm, hidden, weight_fp32, bias, epsilon);
//   auto norm_result = GetItem(native_layer_norm_output, Value(0));

//   // Update outputs
//   auto norm_result_is_x0_dtype = [&]() { Return(norm_result); };
//   auto norm_result_is_not_x0_dtype = [&]() { Return(Call(Prim(Cast), norm_result, x0_dtype)); }
//   norm_result = If(Equal(DTypeId(norm_result), x0_dtype), norm_result_is_x0_dtype, norm_result_is_not_x0_dtype,
//                    (norm_result, x0_dtype));

//   auto is_prenorm = [&]() {
//     auto pre_norm_is_residual_dtype = [&]() { Return(pre_norm); };
//     auto pre_norm_is_not_residual_dtype = [&]() { Return(Call(Prim(Cast), pre_norm, residual_dtype)); }
//     Return(If(Equal(DTypeId(pre_norm), residual_dtype), pre_norm_is_residual_dtype, pre_norm_is_not_residual_dtype,
//               (pre_norm, residual_dtype)));
//   };
// //   auto is_not_prenorm = [&]() { Return(Call(NewEmpty), Shape(residual), Value(kNone), Value(kNone)); }; // 王振邦记录：这里实际上需要返回空Tensor，应该如何写？
// //   auto pre_norm_result = If(prenorm, is_prenorm, is_not_prenorm);

// //   auto return_dropout_mask = [&]() { Return(mask); };
// //   auto return_not_dropout_mask = [&]() { Return(Call(Prim(NewEmpty), x0_shape, x0_dtype)); }
// //   auto mask_result = If(return_dropout_mask, return_dropout_mask, return_not_dropout_mask);

//   auto pre_norm_is_residual_dtype = [&]() { Return(pre_norm); };
//   auto pre_norm_is_not_residual_dtype = [&]() { Return(Call(Prim(Cast), pre_norm, residual_dtype)); }
//   auto pre_norm_result = If(Equal(DTypeId(pre_norm), residual_dtype), pre_norm_is_residual_dtype, pre_norm_is_not_residual_dtype,
//                             (pre_norm, residual_dtype));

//   auto cond1 = And(prenorm, return_dropout_mask);
//   auto cond2 = And(prenorm, Not(return_dropout_mask));
//   auto cond3 = And(Not(prenorm), return_dropout_mask);
//   auto return_norm_prenorm_mask = [&]() {
//     Return(Tuple(norm_result, pre_norm_result, mask));
//   };
//   auto return_norm_prenorm = [&]() {
//     Return(Tuple(norm_result, pre_norm_result));
//   };
//   auto return_norm_mask = [&]() {
//     Return(Tuple(norm_result, mask));
//   };
//   auto return_norm = [&]() {
//     Return(norm_result);
//   };
//   Return(If({{cond1, return_norm_prenorm_mask}, {cond2, return_norm_prenorm}, {cond3, return_norm_mask}}, return_norm));
// }
// EndFunction(DropoutAddLayerNorm)
// }  // namespace mindspore::prim