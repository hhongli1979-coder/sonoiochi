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

#include "mindspore/ccsrc/frontend/operator/meta_dsl/func_op/diff.h"
#include "ir/dtype/type.h"
#include "utils/shape_utils.h"
#include "utils/core_op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/structure_ops.h"
#include "mindspore/ops/ops_utils/op_constants.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_n.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_l.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"

namespace mindspore::prim {
BeginFunction(Diff, input, n, dim, prepend, append) {
  auto prepend_not_null = [&](){ Return(List(prepend, input));};
  auto append_not_null = [&](){ Return(List(input, append));};
  auto prepend_append_not_null = [&](){ Return(List(prepend, input, append));};
  auto input_tensor = If(IsNotNone(prepend) && IsNotNone(append), prepend_append_not_null,
                        If(IsNotNone(prepend), prepend_not_null,
                            If(IsNotNone(append), append_not_null, List(), (input, append)),
                            (input, prepend)
                          ), (prepend, input, append));

  dim = If(IsNone(dim), Value(-1), dim, (dim));
  n = If(IsNone(n), Value(1), n, (n));
  auto input_shape = Shape(input);
  auto out_len = ScalarSub(GetItem(input_shape, dim), 1);
  auto is_bool = IsTensorBoolCond(input);

  auto is_bool = [&](NodePtr &index, NodePtr &final_out, NodePtr &dim, NodePtr &out_len){
    If(Equal(index, Value(0)), nullptr,, ())
  };
  auto is_other = [&]()
  auto final_out = For(Value(0), n, ,input_tensor);
  Return(final_out);
}

// if(is_bool){
//     final_out = logical_xor(narrow(final_out, dim, std::make_shared<mindspore::Int64Imm>(1), out_len),
//                             narrow(final_out, dim, std::make_shared<mindspore::Int64Imm>(0), out_len));
//   } else{
//     final_out = sub(narrow(final_out, dim, std::make_shared<mindspore::Int64Imm>(1), out_len),
//                     narrow(final_out, dim, std::make_shared<mindspore::Int64Imm>(0), out_len));
//   }
//   if(out_len == 0){
//     break;
//   }
//   out_len -= 1;


EndFunction(Diff)
}  // namespace mindspore::prim