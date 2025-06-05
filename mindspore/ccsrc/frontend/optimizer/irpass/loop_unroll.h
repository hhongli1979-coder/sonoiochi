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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_LOOP_UNROLL_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_LOOP_UNROLL_H_

#include "base/base.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/anf_visitor.h"

namespace mindspore {
namespace opt {
namespace irpass {
// LoopUnroll for ops.Scan
class LoopUnrollBase : public AnfVisitor {
 public:
  explicit LoopUnrollBase(bool need_check_primJ, bool need_process);
  ~LoopUnrollBase() override = default;
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override;
  bool NeedProcessScan(const AnfNodePtr &node);

 private:
  bool need_check_primJ_;
  bool need_process_;
  void set_need_check_primJ() { need_check_primJ_ = false; }
};

class LoopUnrollBeforeGrad : public LoopUnrollBase {
 public:
  explicit LoopUnrollBeforeGrad(bool need_check_primJ = true, bool need_process = false);
  ~LoopUnrollBeforeGrad() override = default;
};

class LoopUnrollAfterGrad : public LoopUnrollBase {
 public:
  explicit LoopUnrollAfterGrad(bool need_check_primJ = false, bool need_process = true);
  ~LoopUnrollAfterGrad() override = default;
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // #ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_LOOP_UNROLL_H_
