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

#ifndef MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_OP_DECLARE_TRANSFORM_FUSION_OPS_DECLARE_H_
#define MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_OP_DECLARE_TRANSFORM_FUSION_OPS_DECLARE_H_

#include "utils/hash_map.h"
#include "transform/graph_ir/op_declare/op_declare_macro.h"
#include "transform/graph_ir/custom_op_proto/cust_other_ops.h"
#include "transform/graph_ir/custom_op_proto/flash_attention.h"
#include "inc/ops/experiment_ops.h"

DECLARE_OP_ADAPTER(KVCacheMgr)
DECLARE_OP_USE_OUTPUT(KVCacheMgr)

DECLARE_OP_ADAPTER(FlashAttention)
DECLARE_OP_USE_OUTPUT(FlashAttention)

#include "graph/operator_reg.h"
#include "graph/operator.h"

/* clang-format off */
namespace ge {
REG_OP(FFN)
  .INPUT(x, TensorType({DT_INT8, DT_FLOAT16}))
  .INPUT(weight1, TensorType({DT_INT8, DT_FLOAT16}))
  .INPUT(weight2, TensorType({DT_INT8, DT_FLOAT16}))
  .OPTIONAL_INPUT(expert_tokens, TensorType({DT_INT64}))
  .OPTIONAL_INPUT(bias1, TensorType({DT_INT32, DT_FLOAT16}))
  .OPTIONAL_INPUT(bias2, TensorType({DT_INT32, DT_FLOAT16}))
  .OPTIONAL_INPUT(scale, TensorType({DT_FLOAT}))
  .OPTIONAL_INPUT(offset, TensorType({DT_FLOAT}))
  .OPTIONAL_INPUT(deq_scale1, TensorType({DT_UINT64}))
  .OPTIONAL_INPUT(deq_scale2, TensorType({DT_UINT64}))
  .OUTPUT(y, TensorType({DT_INT8, DT_FLOAT16}))
  .REQUIRED_ATTR(activation, String)
  .ATTR(inner_precise, Int, 0)
  .OP_END_FACTORY_REG(FFN);
}  // namespace ge

DECLARE_OP_ADAPTER(FFN)
DECLARE_OP_USE_OUTPUT(FFN)

#endif  // MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_OP_DECLARE_TRANSFORM_FUSION_OPS_DECLARE_H_
