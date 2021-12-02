/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "src/expression/exportInput.h"
#include "src/expression/ops.h"
namespace mindspore {
namespace lite {

void ExportInput::MakeEntry(Net *net, EXPR *expr) {
  InputM *input = static_cast<InputM *>(expr->node());
  auto id = net->session()->meta_graph()->allTensors.size();
  auto in_tensor = CreateTensor(expr->name() + std::to_string(id + 1), mindspore::lite::NodeType_CNode,
                                kNumberTypeFloat32, input->dims());
  net->session()->UpdateOutput(expr);
  net->session()->meta_graph()->allTensors.emplace_back(std::move(in_tensor));
}
}  // namespace lite
}  // namespace mindspore
