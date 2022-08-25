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
#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_QUANT_HELPER_SUPPLEMENT_WEIGHT_QUANT_PARAM_PASS_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_QUANT_HELPER_SUPPLEMENT_WEIGHT_QUANT_PARAM_PASS_H_

#include "tools/common/node_util.h"

namespace mindspore::lite::quant {
class SupplementWeightQuantParamPass {
 public:
  explicit SupplementWeightQuantParamPass(const FuncGraphPtr &func_graph) : func_graph_(func_graph) {}
  ~SupplementWeightQuantParamPass() = default;

  int Supplement();

 private:
  bool CheckLackWeightQuant(const CNodePtr &cnode);

  int DoWeightQuant(const CNodePtr &cnode);

  FuncGraphPtr func_graph_ = nullptr;
};
}  // namespace mindspore::lite::quant
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_QUANT_HELPER_SUPPLEMENT_WEIGHT_QUANT_PARAM_PASS_H_
