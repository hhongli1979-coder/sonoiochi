/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_DYNAMIC_INFER_MOD_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_DYNAMIC_INFER_MOD_H_
#include "ir/anf.h"
#include "base/base.h"
#include "include/backend/visible.h"
namespace mindspore {
namespace kernel {

enum class DynamicInferStatus { kSuccess = 0, kSymbolEngineFailure = 1, kUnexpectedError = 2 };

class BACKEND_EXPORT DynamicInferMod {
 public:
  DynamicInferMod() = default;
  virtual ~DynamicInferMod() = default;
  virtual DynamicInferStatus InferShape(const CNodePtr &cnode, const FuncGraphPtr &func_graph,
                                        const AbstractBasePtrList &inputs_abs) = 0;
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_DYNAMIC_INFER_MOD_H_
