/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/optimizer/mindir/quant_dtype_cast_adjust.h"

#include <vector>
#include <memory>

#include "include/common/utils/utils.h"
#include "utils/ms_context.h"
#include "backend/common/optimizer/helper.h"
#include "include/common/utils/anfalgo.h"
#include "utils/trace_base.h"
#include "ops/op_name.h"

namespace mindspore {
namespace opt {
const BaseRef QuantDTypeCastAdjust::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  auto prim = std::make_shared<Primitive>(kQuantDTypeCastOpName);
  return VectorRef({prim, Xs});
}

const AnfNodePtr QuantDTypeCastAdjust::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                               const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(func_graph);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto primitive = common::AnfAlgo::GetCNodePrimitive(cnode);
  MS_EXCEPTION_IF_NULL(primitive);
  MS_LOG(ERROR) << cnode->fullname_with_scope();
  auto quant_node = cnode->input(kIndex1);
  if (quant_node->isa<Parameter>()) {
    auto parameter_ptr = quant_node->cast<ParameterPtr>();
    auto tensor = parameter_ptr->default_param()->cast<tensor::TensorPtr>();
    if (tensor == nullptr || tensor->Size() == 0) {
      return nullptr;
    }
    MS_LOG(INFO) << quant_node->fullname_with_scope() << " tensor shape is " << tensor->shape_c() << " tensor size is "
                 << tensor->Size() << " dtype is " << tensor->data_type_c();
  }
  return nullptr;
}
}  // namespace opt
}  // namespace mindspore
