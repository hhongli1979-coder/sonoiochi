/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_JIT_GRAD_COMPILE_GRAD_GRAPHS_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_JIT_GRAD_COMPILE_GRAD_GRAPHS_H_

#include <string>
#include <utility>
#include <vector>
#include "ir/anf.h"
#include "frontend/optimizer/optimizer.h"

namespace mindspore {
namespace opt {
FRONTEND_EXPORT std::pair<FuncGraphPtr, FuncGraphPtr> GenerateBpropAndForwardGraph(const FuncGraphPtr &fprop_graph,
                                                                                   const std::string &phase,
                                                                                   bool need_reuse_forward_node = true);
void GenerateGradJitGraph(const pipeline::ResourcePtr &resource, const std::string &phase);
void InvalidDoutCheckExecute(const std::string &cache_key, const std::vector<bool> &need_grads);
void ClearInvalidViewDoutCheck();
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_JIT_GRAD_COMPILE_GRAD_GRAPHS_H_
