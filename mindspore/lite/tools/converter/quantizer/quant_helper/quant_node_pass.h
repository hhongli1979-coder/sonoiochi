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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_QUANT_HELPER_QUANT_NODE_PASS_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_QUANT_HELPER_QUANT_NODE_PASS_H_

#include "base/base.h"
#include "ir/anf.h"
#include "ir/func_graph.h"
#include "tools/converter/quantizer/quant_param_holder.h"

namespace mindspore::lite::quant {
class QuantNodePass {
 public:
  explicit QuantNodePass(const FuncGraphPtr &func_graph) : func_graph_(func_graph) {}
  ~QuantNodePass() = default;
  int quant();

 private:
  int QuantActivation();
  // ParamterNode and Value Node
  int QuantWeight();
  // Adjust zp_scale = a_scale * b_scale
  int UpdataBiasQuantParam();
  // Quant with int32. Update int8 -> int32.
  int QuantBias();

 private:
  FuncGraphPtr func_graph_ = nullptr;
};
}  // namespace mindspore::lite::quant
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_QUANT_HELPER_QUANT_NODE_PASS_H_
