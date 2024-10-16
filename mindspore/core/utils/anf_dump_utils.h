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
#ifndef MINDSPORE_CORE_UTILS_ANF_DUMP_UTILS_H_
#define MINDSPORE_CORE_UTILS_ANF_DUMP_UTILS_H_

#include <string>
#include <memory>
#include <utility>
#include <functional>

#include "ir/anf.h"
#include "ir/dtype/type.h"
#include "utils/callback_handler.h"

namespace mindspore {
MS_CORE_API std::string GetNodeFuncStr(const AnfNodePtr &nd);
MS_CORE_API std::string GetKernelNodeName(const AnfNodePtr &anf_node);

class MS_CORE_API AnfDumpHandler {
  HANDLER_DEFINE(std::string, PrintInputTypeShapeFormat, AnfNodePtr);
  HANDLER_DEFINE(std::string, PrintOutputTypeShapeFormat, AnfNodePtr);
  HANDLER_DEFINE(std::string, PrintInputKernelObjectTypes, AnfNodePtr);
  HANDLER_DEFINE(std::string, PrintOutputKernelObjectTypes, AnfNodePtr);
  HANDLER_DEFINE(ValuePtr, InStrategyValue, AnfNodePtr);
  HANDLER_DEFINE(ValuePtr, InStrategyStageValue, AnfNodePtr);
  HANDLER_DEFINE(ValuePtr, OutStrategyValue, AnfNodePtr);
  HANDLER_DEFINE(std::string, ValueNodeStr, ValueNodePtr);
  HANDLER_DEFINE(void, DumpDat, std::string, FuncGraphPtr);
};
}  // namespace mindspore
#endif  // MINDSPORE_CORE_UTILS_ANF_DUMP_UTILS_H_
