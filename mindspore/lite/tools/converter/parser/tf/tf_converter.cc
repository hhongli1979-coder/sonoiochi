/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "tools/converter/parser/tf/tf_converter.h"
#include "tools/optimizer/graph/functionalize_control_op_pass.h"

namespace mindspore::lite {
STATUS TFConverter::AdjustForDiffFmk(std::set<FuncGraphPtr> &func_graphs) {
  for (auto func_graph : func_graphs) {
    MS_LOG(ERROR) << "do adjust for control flow.";
    auto functionalize_control_op_pass = std::make_shared<opt::FunctionalizeControlOpPass>();
    if (!functionalize_control_op_pass->Run(func_graph)) {
      MS_LOG(ERROR) << "functionalize control op pass failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
      return RET_ERROR;
    }
  }
  return RET_OK;
}

}  // namespace mindspore::lite
