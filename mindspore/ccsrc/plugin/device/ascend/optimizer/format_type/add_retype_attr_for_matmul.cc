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

#include "plugin/device/ascend/optimizer/format_type/add_retype_attr_for_matmul.h"
#include <unordered_set>
#include <string>
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
namespace {
const std::unordered_set<string> kMatMulNamed = {kMatMulOpName, kBatchMatMulOpName};

bool IsOutputTypeChanged(const AnfNodePtr node) {
  MS_EXCEPTION_IF_NULL(node);
  auto output_type = common::AnfAlgo::GetOutputInferDataType(node, 0);
  auto input_type = common::AnfAlgo::GetPrevNodeOutputInferDataType(node, 0);
  return output_type != input_type;
}
}  // namespace

const AnfNodePtr AddRetypeAttrForMatMul::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                 const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto primitive = common::AnfAlgo::GetCNodePrimitive(node);
  MS_EXCEPTION_IF_NULL(primitive);
  if (!kMatMulNamed.count(primitive->ToString())) {
    MS_LOG(DEBUG) << "The node is not MatMul/BatchMatMul.";
    return nullptr;
  }
  if (IsOutputTypeChanged(node)) {
    MS_LOG(DEBUG) << "The output type of node:" << node->fullname_with_scope() << " is changed.";
    common::AnfAlgo::SetNodeAttr(kAttrOutputReType, MakeValue(true), node);
  } else {
    common::AnfAlgo::SetNodeAttr(kAttrOutputReType, MakeValue(false), node);
  }
  return node;
}
}  // namespace opt
}  // namespace mindspore
