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
#ifndef MINDSPORE_SLICE_TO_TUPLE_H
#define MINDSPORE_SLICE_TO_TUPLE_H

#include "base/base.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/optimizer/optimizer.h"

namespace mindspore {
namespace opt {
namespace irpass {
// {prim::kPrimSliceGetItem, S, "start"} => {prim::kPrimTupleGetItem, S, 0}
// {prim::kPrimSliceGetItem, S, "stop"} => {prim::kPrimTupleGetItem, S, 1}
// {prim::kPrimSliceGetItem, S, "step"} => {prim::kPrimTupleGetItem, S, 2}
// {prim::kPrimMakeSlice, {X, Y, Z}} => {prim::kPrimMakeTuple, {X, Y, Z}}
class SliceToTuple : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override;
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_SLICE_TO_TUPLE_H
