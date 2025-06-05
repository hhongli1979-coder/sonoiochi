/**
 * Copyright 2024-2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_ADD_FORWARD_MONAD_DEPEND_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_ADD_FORWARD_MONAD_DEPEND_H_

#include "base/base.h"
#include "frontend/optimizer/optimizer.h"

namespace mindspore {
namespace opt {
namespace irpass {
// The origin pattern:
// %0 = U
// %1 = call fprop(x, y, %0)
// %2 = get_item(%1, 1)
// %3 = %2[@@bprop](dout)
//
// graph bprop(dout):
//   %0 = side_effect_mem_op(dout)
//
// After the pass:
// kLevelNone(no changes)
// %0 = U
// %1 = call fprop(x, y, %0)
// %2 = get_item(%1, 1)
// %3 = %2[@@bprop](dout)
//
// graph bprop(dout):
//   %0 = side_effect_mem_op(dout)
//
// kLevelTop
// %0 = U
// %1 = call fprop(x, y, %0)
// %2 = get_item(%1, 1)
// %3 = %2[@@bprop](dout, %0)
//
// graph bprop(dout, u):
//   %0 = side_effect_mem_op(dout, u)
//
// kLevelWhole
// %0 = U
// %1 = call fprop(x, y, %0)
// %2 = UpdateState(U, %1)
// %3 = get_item(%1, 1)
// %4 = %3[@@bprop](dout, %2)
//
// graph bprop(dout, u):
//   %0 = side_effect_mem_op(dout, u)
bool AddForwardMonadDepend(const FuncGraphPtr &root, const opt::OptimizerPtr &opt);
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_ADD_FORWARD_MONAD_DEPEND_H_
