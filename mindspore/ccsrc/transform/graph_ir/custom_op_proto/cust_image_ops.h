/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_GRAPH_IR_CUSTOM_OP_PROTO_CUST_MATH_OPS_H_
#define MINDSPORE_CCSRC_GRAPH_IR_CUSTOM_OP_PROTO_CUST_MATH_OPS_H_

#include "graph/operator_reg.h"
#include "graph/operator.h"
#include "transform/graph_ir/custom_op_proto/op_proto_macro.h"

/* clang-format off */

namespace ge {
REG_CUST_OP(UpsampleNearest3d)
  .INPUT(x, TensorType({DT_DOUBLE, DT_FLOAT, DT_FLOAT16, DT_UINT8}))
  .INPUT(output_size_or_scales, TensorType({DT_FLOAT, DT_INT32, DT_INT64}))
  .OUTPUT(y, TensorType({DT_DOUBLE, DT_FLOAT, DT_FLOAT16, DT_UINT8}))
  .REQUIRED_ATTR(none_list, ListInt)
  .CUST_OP_END_FACTORY_REG(UpsampleNearest3d)

REG_CUST_OP(UpsampleNearest3dGrad)
  .INPUT(grad_output, TensorType({DT_DOUBLE, DT_FLOAT, DT_FLOAT16}))
  .INPUT(input_size, TensorType({DT_INT32, DT_INT64}))
  .INPUT(output_size_or_scales, TensorType({DT_FLOAT, DT_INT32, DT_INT64}))
  .OUTPUT(y, TensorType({DT_DOUBLE, DT_FLOAT, DT_FLOAT16}))
  .REQUIRED_ATTR(none_list, ListInt)
  .CUST_OP_END_FACTORY_REG(UpsampleNearest3dGrad)

REG_CUST_OP(UpsampleTrilinear3d)
  .INPUT(x, TensorType({DT_DOUBLE, DT_FLOAT, DT_FLOAT16}))
  .INPUT(output_size_or_scales, TensorType({DT_FLOAT, DT_INT32, DT_INT64}))
  .OUTPUT(y, TensorType({DT_DOUBLE, DT_FLOAT, DT_FLOAT16}))
  .REQUIRED_ATTR(align_corners, Bool)
  .REQUIRED_ATTR(none_list, ListInt)
  .CUST_OP_END_FACTORY_REG(UpsampleTrilinear3d)

REG_CUST_OP(UpsampleTrilinear3dGrad)
  .INPUT(grad_output, TensorType({DT_DOUBLE, DT_FLOAT, DT_FLOAT16}))
  .INPUT(input_size, TensorType({DT_INT32, DT_INT64}))
  .INPUT(output_size_or_scales, TensorType({DT_FLOAT, DT_INT32, DT_INT64}))
  .OUTPUT(y, TensorType({DT_DOUBLE, DT_FLOAT, DT_FLOAT16}))
  .REQUIRED_ATTR(align_corners, Bool)
  .REQUIRED_ATTR(none_list, ListInt)
  .CUST_OP_END_FACTORY_REG(UpsampleTrilinear3dGrad)
}  // namespace ge
#endif  // MINDSPORE_CCSRC_GRAPH_IR_CUSTOM_OP_PROTO_CUST_MATH_OPS_H_

