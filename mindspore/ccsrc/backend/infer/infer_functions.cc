/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "backend/infer/infer_functions.h"
#include <algorithm>
#include <functional>
#include <iterator>
#include <numeric>
#include "abstract/abstract_value.h"
#include "abstract/ops/infer_functions.h"
#include "abstract/param_validator.h"
#include "abstract/utils.h"
#include "ops/op_utils.h"
#include "ops/op_name.h"
#include "utils/anf_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/shape_utils.h"
#include "ops/exp.h"
#include "ops/log.h"
#include "ops/reciprocal.h"
#include "ops/real_div.h"
#include "ops/add.h"
#include "ops/arg_min.h"
#include "ops/equal.h"
#include "ops/greater_equal.h"
#include "ops/greater.h"
#include "ops/not_equal.h"
#include "ops/neg.h"
#include "ops/mul.h"
#include "ops/mod.h"
#include "ops/sub.h"
#include "ops/strided_slice.h"
#include "ops/strided_slice_v2.h"
#include "ops/grad/strided_slice_v2_grad.h"
#include "ops/tile.h"
#include "ops/slice.h"
#include "ops/grad/slice_grad.h"
#include "ops/lstm.h"
#include "ops/stack.h"
#include "ops/rpc_recv.h"
#include "ops/rpc_send.h"
#include "ops/tensor_scatter_arithmetic.h"
#include "ops/max_pool.h"
#include "ops/grad/max_pool_grad.h"
#include "ops/dropout.h"
#include "ops/extract_image_patches.h"
#include "ops/grad/max_pool_grad_with_argmax.h"
#include "ops/max_pool_with_argmax.h"
#include "ops/mirror_pad.h"
#include "ops/opaquePredicate.h"
#include "ops/square.h"
#include "backend/infer/primitive_infer_map.h"

namespace mindspore {
namespace abstract {
AbstractBasePtr InferImplConcatOffset(const AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                      const AbstractBasePtrList &args_spec_list) {
  MS_EXCEPTION_IF_NULL(primitive);
  const std::string op_name = primitive->name();
  if (args_spec_list.empty()) {
    MS_LOG(EXCEPTION) << "args_spec_list is empty.";
  }

  AbstractTuplePtr arg = nullptr;
  AbstractTensorPtr tensor_base = nullptr;
  size_t tuple_len = 0;
  MS_EXCEPTION_IF_NULL(args_spec_list[0]);
  if (args_spec_list[0]->isa<AbstractTuple>()) {
    CheckArgsSize(op_name, args_spec_list, 1);
    arg = CheckArg<AbstractTuple>(op_name, args_spec_list, 0);
    tuple_len = arg->elements().size();
    tensor_base = CheckArg<AbstractTensor>(op_name, arg->elements(), 0);
  } else if (args_spec_list[0]->isa<AbstractTensor>()) {
    tuple_len = args_spec_list.size();
    tensor_base = CheckArg<AbstractTensor>(op_name, args_spec_list, 0);
  }

  MS_EXCEPTION_IF_NULL(tensor_base);
  ShapeVector shape_base = tensor_base->shape()->shape();
  size_t rank = shape_base.size();
  ShapeVector out_shape{SizeToLong(tuple_len), SizeToLong(rank)};
  TypePtr out_type = kInt64;
  return std::make_shared<AbstractTensor>(out_type, std::make_shared<Shape>(out_shape));
}

AbstractBasePtr InferImplTransData(const AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                   const AbstractBasePtrList &args_spec_list) {
  // An object of a subclass of AbstractBase
  CheckArgsSize(primitive->name(), args_spec_list, 1);
  auto output = args_spec_list[0];
  MS_EXCEPTION_IF_NULL(output);
  return output;
}

AbstractBasePtr InferImplAdamApplyOne(const AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                      const AbstractBasePtrList &args_spec_list) {
  // An object of a subclass of AbstractBase
  CheckArgsSize(primitive->name(), args_spec_list, 10);
  auto input0 = args_spec_list[0];
  auto input1 = args_spec_list[1];
  auto input2 = args_spec_list[2];
  auto input3 = args_spec_list[3];
  auto input4 = args_spec_list[4];
  auto mul0_x = args_spec_list[5];
  auto mul1_x = args_spec_list[6];
  auto mul2_x = args_spec_list[7];
  auto mul3_x = args_spec_list[8];
  auto add2_y = args_spec_list[9];

  auto square0 = ops::SquareInfer(nullptr, primitive, {input0});
  auto mul1 = ops::MulInfer(nullptr, primitive, {mul1_x, input0});
  auto mul0 = ops::MulInfer(nullptr, primitive, {mul0_x, input2});
  auto mul2 = ops::MulInfer(nullptr, primitive, {mul2_x, input1});
  auto mul3 = ops::MulInfer(nullptr, primitive, {mul3_x, square0});
  auto add0 = ops::AddInfer(nullptr, primitive, {mul0, mul1});
  auto add1 = ops::AddInfer(nullptr, primitive, {mul2, mul3});
  auto sqrt0 = InferImplSqrt(nullptr, primitive, {add1});
  auto add2 = ops::AddInfer(nullptr, primitive, {add2_y, sqrt0});
  auto true_div0 = ops::RealDivInfer(nullptr, primitive, {add0, add2});
  auto mul4 = ops::MulInfer(nullptr, primitive, {input4, true_div0});
  auto sub0 = ops::SubInfer(nullptr, primitive, {input3, mul4});

  AbstractBasePtrList rets = {add1, add0, sub0};
  return std::make_shared<AbstractTuple>(rets);
}

AbstractBasePtr InferImplAdamApplyOneWithDecay(const AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                               const AbstractBasePtrList &args_spec_list) {
  // An object of a subclass of AbstractBase
  CheckArgsSize(primitive->name(), args_spec_list, 11);
  auto input0 = args_spec_list[0];
  auto input1 = args_spec_list[1];
  auto input2 = args_spec_list[2];
  auto input3 = args_spec_list[3];
  auto input4 = args_spec_list[4];
  auto mul0_x = args_spec_list[5];
  auto mul1_x = args_spec_list[6];
  auto mul2_x = args_spec_list[7];
  auto mul3_x = args_spec_list[8];
  auto mul4_x = args_spec_list[9];
  auto add2_y = args_spec_list[10];

  auto mul0 = ops::MulInfer(nullptr, primitive, {mul0_x, input2});
  auto mul1 = ops::MulInfer(nullptr, primitive, {mul1_x, input0});
  auto square0 = ops::SquareInfer(nullptr, primitive, {input0});
  auto add0 = ops::AddInfer(nullptr, primitive, {mul0, mul1});
  auto mul2 = ops::MulInfer(nullptr, primitive, {mul2_x, input1});
  auto mul3 = ops::MulInfer(nullptr, primitive, {mul3_x, square0});
  auto add1 = ops::AddInfer(nullptr, primitive, {mul2, mul3});
  auto sqrt0 = InferImplSqrt(nullptr, primitive, {add1});
  auto add2 = ops::AddInfer(nullptr, primitive, {add2_y, sqrt0});
  auto mul4 = ops::MulInfer(nullptr, primitive, {mul4_x, input3});
  auto real_div0 = ops::RealDivInfer(nullptr, primitive, {add0, add2});
  auto add3 = ops::AddInfer(nullptr, primitive, {mul4, real_div0});
  auto mul5 = ops::MulInfer(nullptr, primitive, {input4, add3});
  auto sub0 = ops::SubInfer(nullptr, primitive, {input3, mul5});
  AbstractBasePtrList rets = {add1, add0, sub0};
  return std::make_shared<AbstractTuple>(rets);
}
REGISTER_PRIMITIVE_BACKEND_EVAL_IMPL(TransposeNOD, prim::kPrimTransposeNOD, abstract::InferImplTranspose, nullptr)
REGISTER_PRIMITIVE_BACKEND_EVAL_IMPL(TransData, prim::kPrimTransData, abstract::InferImplTransData, nullptr)
REGISTER_PRIMITIVE_BACKEND_EVAL_IMPL(AdamApplyOne, prim::kPrimAdamApplyOne, abstract::InferImplAdamApplyOne, nullptr)
REGISTER_PRIMITIVE_BACKEND_EVAL_IMPL(AdamApplyOneWithDecay, prim::kPrimAdamApplyOneWithDecay,
                                     abstract::InferImplAdamApplyOneWithDecay, nullptr)
}  // namespace abstract
}  // namespace mindspore
