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

#include "mindspore/ccsrc/frontend/operator/meta_dsl/func_op/fp32_to_bf16.h"
#include "ir/dtype/type.h"
#include "utils/shape_utils.h"
#include "utils/core_op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/ops_utils/op_constants.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_i.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_v.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_r.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_o.h"


namespace mindspore::prim {
void CheckFp32ToBf16Inputs(const PrimitivePtr &primitive, const AbstractBasePtrList &input_args) {
  MS_LOG(WARNING) << "liuzihan debug check inputs";
  const auto &input_dtype = input_args[kIndex0]->GetType()->cast<TensorTypePtr>()->element()->type_id();
  if (input_dtype != kNumberTypeFloat32) {
    MS_EXCEPTION(TypeError) << "For primitive '" << primitive->name() << "', the input type must be float32, but got "
                            << TypeIdToString(input_dtype);
  }
}

BeginFunction(Fp32ToBf16, input) {

  auto ori_input_shape = Shape(input);
  auto dtype_view_tensor = Call(Prim(ViewDtype), input, Value(static_cast<int64_t>(kNumberTypeBFloat16)));
  auto extended_input_shape = Shape(dtype_view_tensor);
  auto reshape_tensor = Call(Prim(Reshape), dtype_view_tensor, Tuple(Value(-1), Value(2)));
  auto transpose_tensor = Call(Prim(Transpose), reshape_tensor, Tuple(Value(1), Value(0)));
  reshape_tensor = Call(Prim(Reshape), transpose_tensor, extended_input_shape);
  auto output_tensor = Call(Prim(InplaceCopy), dtype_view_tensor, reshape_tensor);

  // auto view_tensor_split = Call(Prim(Split), transpose_tensor, Value(0), Value(2));
  auto view_tensor_split = Call(Prim(Split), Call(Prim(Reshape), output_tensor, Tuple(Value(2), Value(-1))), Value(0), Value(2));
  auto output_bf16_tensor = GetItem(view_tensor_split, Value(1));
  auto output_res_tensor = GetItem(view_tensor_split, Value(0));
  output_bf16_tensor = Call(Prim(Reshape), output_bf16_tensor, ori_input_shape);
  output_res_tensor = Call(Prim(Reshape), output_res_tensor, ori_input_shape);
  // Return(output_bf16_tensor);
  Return(List(output_bf16_tensor, output_res_tensor));

}
EndFunction(Fp32ToBf16)
}  // namespace mindspore::prim
