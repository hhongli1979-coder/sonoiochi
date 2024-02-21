/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.  All rights reserved.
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

#ifndef CUSTOMIZE_OP_PROTO_INC_FUSED_OVERFLOW_OP_H
#define CUSTOMIZE_OP_PROTO_INC_FUSED_OVERFLOW_OP_H

#include "op_proto_macro.h"

namespace ge {
/**
* @brief Judge the input wheather contains inf/nan. \n

* @par Inputs:
* @li x: A Tensor.

* @par Outputs:
* @li cond: A Tensor. types:int64, shape (1,).
*/
REG_CUST_OP(FusedOverflow)
  .INPUT(x, TensorType({DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_FLOAT16, DT_FLOAT, DT_INT32}))
  .OUTPUT(cond, TensorType({DT_INT64}))
  .CUST_OP_END_FACTORY_REG(FusedOverflow);
}  // namespace ge
#endif