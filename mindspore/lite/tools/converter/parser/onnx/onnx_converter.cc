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

#include "tools/converter/parser/onnx/onnx_converter.h"
#include "tools/optimizer/graph/onnx_inputs_adjust_pass.h"
#include "tools/optimizer/graph/onnx_pad_adjust_pass.h"

namespace mindspore::lite {
STATUS OnnxConverter::AdjustForDiffFmk(std::set<FuncGraphPtr> &func_graphs) {
  for (auto func_graph : func_graphs) {
    auto onnx_adjust_pass = std::make_shared<opt::OnnxInputAdjustOpPass>();
    if (!onnx_adjust_pass->Run(func_graph)) {
      MS_LOG(ERROR) << "onnx adjust failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
      return RET_ERROR;
    }
    auto onnx_pad_adjust_pass = std::make_shared<opt::OnnxPadAdjustPass>();
    if (!onnx_pad_adjust_pass->Run(func_graph)) {
      MS_LOG(ERROR) << "onnx pad adjust failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
      return RET_ERROR;
    }
  }
  return RET_OK;
}

}  // namespace mindspore::lite
