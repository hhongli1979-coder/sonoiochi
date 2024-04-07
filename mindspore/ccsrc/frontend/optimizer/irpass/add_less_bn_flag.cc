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

#include "frontend/optimizer/irpass/add_less_bn_flag.h"

#include "mindspore/core/ops/nn_op_name.h"

namespace mindspore {
namespace opt {
namespace irpass {
namespace {
const auto kLessBatchNormalizationPassName = "less_bn";
const auto kBoostType = "boost_type";
}  // namespace

AnfNodePtr AddLessBNFlag::operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  // TODO(jiaorui) delete
  MS_LOG(INFO) << "Start add less bn flag:" << node->fullname_with_scope();
  const auto &fg = node->func_graph();
  MS_EXCEPTION_IF_NULL(fg);
  auto cnode = node->cast<CNodePtr>();
  if (fg->has_attr(kLessBatchNormalizationPassName) || cnode == nullptr ||
      GetCNodeFuncName(cnode) != kBatchNormOpName) {
    return nullptr;
  }

  if (common::AnfAlgo::HasNodeAttr(kBoostType, cnode) &&
      common::AnfAlgo::GetNodeAttr<std::string>(cnode, kBoostType) == kLessBatchNormalizationPassName) {
    fg->set_attr(kLessBatchNormalizationPassName, MakeValue(true));
    MS_LOG(INFO) << "Add less BN flag to graph " << fg->ToString();
  }
  return nullptr;
}
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
