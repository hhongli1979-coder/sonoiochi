/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PIPELINE_JIT_PARSE_AUTO_MONAD_H_
#define MINDSPORE_CCSRC_PIPELINE_JIT_PARSE_AUTO_MONAD_H_

#include <string>
#include <memory>
#include "ir/anf.h"
#include "ir/func_graph.h"
#include "base/user_data.h"

namespace mindspore::parse {

struct EffectInfo {
  bool memory = false;                   // has memory side effects, e.g., access global variables.
  bool io = false;                       // has input/output side effects, e.g., print messages.
  inline static std::string key = "EI";  // key used when attached to AnfNode as user data.
};

using EffectInfoPtr = std::shared_ptr<EffectInfo>;

// Get EffectInfo for the given CNode.
EffectInfoPtr GetEffectInfo(const CNodePtr &node);

// Run auto-monad, handle side-effects, called from frontend pipeline.
bool AutoMonad(const FuncGraphPtr &func_graph);

}  // namespace mindspore::parse

#endif  // MINDSPORE_CCSRC_PIPELINE_JIT_PARSE_AUTO_MONAD_H_