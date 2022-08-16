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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_ENHANCER_INSERT_MONAD_FOR_OVERFLOW_CHECK_H
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_ENHANCER_INSERT_MONAD_FOR_OVERFLOW_CHECK_H

#include "backend/common/optimizer/pass.h"
#include "ir/func_graph.h"
#include "ir/anf.h"
#include "backend/common/optimizer/helper.h"
#include "backend/common/optimizer/optimizer.h"
#include "plugin/device/ascend/optimizer/ascend_helper.h"

namespace mindspore {
namespace opt {
class InsertMonadForOverflowCheck : public Pass {
 public:
  InsertMonadForOverflowCheck()
      : Pass("insert_monad_for_overflow_check"), kernel_select_(std::make_shared<KernelSelect>()) {}
  ~InsertMonadForOverflowCheck() override = default;
  bool Run(const FuncGraphPtr &graph) override;

 private:
  AnfNodePtr UpdateState(const FuncGraphPtr func_graph, const AnfNodePtr &state, const AnfNodePtr &input);
  KernelSelectPtr kernel_select_;
};
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_ENHANCER_INSERT_MONAD_FOR_OVERFLOW_CHECK_H
