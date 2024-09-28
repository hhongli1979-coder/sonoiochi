/**
* Copyright 2024 Huawei Technologies Co., Ltd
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

#include "frontend/optimizer/irpass/toref_eliminate.h"

#include <memory>
#include <vector>

#include "mindspore/ops/op_def/framework_ops.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "frontend/operator/ops.h"

namespace mindspore::opt::irpass {
// Covert:
// toref_1 = ToRef(tensor1)
// toref_2 = ToRef(toref_1)
// inplace_node = Inplace(toref_2)
// ...
// To:
// toref_1 = ToRef(tensor1)
// inplace_node = Inplace(toref_1)
// ...
AnfNodePtr ToRefEliminater::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
 auto toref_cnode = dyn_cast<CNode>(node);
 if (toref_cnode == nullptr || toref_cnode->inputs().empty()) {
   MS_LOG(WARNING) << "ToRefEliminater encounter invalid node: " << node->DebugString();
   return nullptr;
 }
 constexpr size_t kFirstInputIndex = 1;
 auto &input_toref = toref_cnode->input(kFirstInputIndex);
 MS_LOG(ERROR) << "toref_cnode:" << toref_cnode->DebugString();
 MS_LOG(ERROR) << "input_toref:" << input_toref->DebugString();
 auto input_abs = input_toref->abstract();
 if (input_abs != nullptr) {
   MS_LOG(ERROR) << "input_abs:" << input_abs->ToString();
 }
 //  if (input_abs != nullptr && input_abs->isa<abstract::AbstractRefTensor>()) {
 //    MS_LOG(ERROR) << "input_toref:" << input_toref->DebugString();
 //    return input_toref;
 //  }
 if (IsPrimitiveCNode(input_toref, prim::kPrimToRef)) {
   MS_LOG(ERROR) << "input_toref:" << input_toref->DebugString();
   return input_toref;
 }
 return nullptr;
}
}  // namespace mindspore::opt::irpass
