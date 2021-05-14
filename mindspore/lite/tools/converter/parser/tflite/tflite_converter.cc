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

#include "tools/converter/parser/tflite/tflite_converter.h"
#include "tools/optimizer/graph/tflite_inputs_adjust_pass.h"

namespace mindspore::lite {
STATUS TfliteConverter::AdjustForDiffFmk(std::set<FuncGraphPtr> &func_graphs) {
  for (auto func_graph : func_graphs) {
    auto optimizer = std::make_shared<opt::GraphOptimizer>();
    auto convert_pm = std::make_shared<opt::PassManager>("anf graph convert pass manager", true);
    convert_pm->AddPass(std::make_shared<opt::TfliteInputsAdjustPass>());
    optimizer->AddPassManager(convert_pm);
    if (optimizer->Optimize(func_graph) == nullptr) {
      MS_LOG(ERROR) << "run graph convert pass failed.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

}  // namespace mindspore::lite
