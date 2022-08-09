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
#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_MINDIR_ROLLBACK_CONVERTED_OPS_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_MINDIR_ROLLBACK_CONVERTED_OPS_H_
#include <string>

#include "utils/hash_map.h"
#include "utils/hash_set.h"
#include "ir/anf.h"
#include "backend/common/optimizer/optimizer.h"
#include "plugin/device/ascend/optimizer/mindir/reg_ascend_const_input_to_attr.h"

namespace mindspore {
namespace opt {
class RollbackConvertedOps : public PatternProcessPass {
 public:
  explicit RollbackConvertedOps(bool multigraph = true) : PatternProcessPass("rollback_converted_ops", multigraph) {}
  ~RollbackConvertedOps() override = default;

  const AnfNodePtr Process(const FuncGraphPtr &, const AnfNodePtr &node, const EquivPtr &) const override;
  CNodePtr ConvertToOriginOp(const CNodePtr &cnode, mindspore::opt::ConvertOpInfo *op_info) const;
  CNodePtr CreateOriginOp(const CNodePtr &cnode, ConvertOpInfo *convert_op_info) const;
  CNodePtr SelectSupported(const CNodePtr &ori_cnode, const CNodePtr &target_cnode) const;
};
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_MINDIR_ROLLBACK_CONVERTED_OPS_H_
