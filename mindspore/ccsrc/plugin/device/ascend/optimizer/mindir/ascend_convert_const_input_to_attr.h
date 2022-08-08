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
#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_MINDIR_ASCEND_CONVERT_CONST_INPUT_TO_ATTR_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_MINDIR_ASCEND_CONVERT_CONST_INPUT_TO_ATTR_H_
#include <string>

#include "utils/hash_map.h"
#include "utils/hash_set.h"
#include "ir/anf.h"
#include "backend/common/optimizer/optimizer.h"
#include "plugin/device/ascend/optimizer/mindir/ascend_const_input_to_attr_factory.h"

namespace mindspore {
namespace opt {
class AscendConvertConstInputToAttr : public PatternProcessPass {
 public:
  explicit AscendConvertConstInputToAttr(bool multigraph = true)
      : PatternProcessPass("ascend_convert_const_input_to_attr", multigraph) {}
  ~AscendConvertConstInputToAttr() override = default;

  const AnfNodePtr Process(const FuncGraphPtr &, const AnfNodePtr &node, const EquivPtr &) const override;
  CNodePtr ConvertToTargetOp(const CNodePtr &cnode, mindspore::opt::ConvertOpInfo *op_info) const;
  CNodePtr CreateTargetOp(const CNodePtr &cnode, ConvertOpInfo *convert_op_info) const;
  CNodePtr CheckSupported(const CNodePtr &ori_cnode, const CNodePtr &target_cnode) const;
};
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_MINDIR_ASCEND_CONVERT_CONST_INPUT_TO_ATTR_H_
