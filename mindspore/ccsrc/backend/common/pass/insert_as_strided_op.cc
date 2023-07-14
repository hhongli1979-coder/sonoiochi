/**
 * Copyright 2023-2023 Huawei Technologies Co., Ltd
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
#include "backend/common/pass/insert_as_strided_op.h"

#include <map>
#include <memory>
#include <tuple>
#include <utility>
#include "mindspore/core/ops/array_ops.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
bool InsertAsStridedOp::Run(const FuncGraphPtr &func_graph) {
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);

  for (const auto &input : func_graph->get_inputs()) {
    MS_EXCEPTION_IF_NULL(input);

    if (!input->isa<Parameter>()) {
      continue;
    }

    auto param = input->cast<ParameterPtr>();
    MS_EXCEPTION_IF_NULL(param);

    auto storage_info = param->storage_info();
    if (storage_info == nullptr) {
      continue;
    }
    MS_EXCEPTION_IF_NULL(storage_info);
    if (storage_info->is_contiguous) {
      continue;
    }


    auto new_abs = input->abstract()->Clone();
    new_abs->set_shape(std::make_shared<abstract::Shape>(storage_info->shape));

    auto as_strided_cnode = func_graph->NewCNode({NewValueNode(prim::kPrimAsStrided), input});
    as_strided_cnode->set_abstract(new_abs);
    // common::AnfAlgo::SetNodeAttr(kAttrOutputIsDynamicShape, MakeValue(true), as_strided_cnode);
    (void)manager->Replace(input, as_strided_cnode);
  }

  return true;
}
}  // namespace opt
}  // namespace mindspore
