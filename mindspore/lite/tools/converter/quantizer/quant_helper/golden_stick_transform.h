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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_GOLDEN_STICK_TRANSFORM_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_GOLDEN_STICK_TRANSFORM_H_

#include <memory>
#include <set>
#include "base/base.h"
#include "tools/converter/cxx_api/converter_para.h"
#include "tools/converter/quantizer/quant_helper/qat_transform.h"

namespace mindspore::lite::quant {
class GoldenStickTransform {
 public:
  explicit GoldenStickTransform(const FuncGraphPtr &func_graph) : func_graph_(func_graph) {}

  ~GoldenStickTransform();

  int Transform();

 private:
  int DoSingleGraphGoldenStickTransform(const FuncGraphPtr &func_graph);

  int SetInputQuantParam(const FuncGraphPtr &func_graph);

  int SetQuantParamWithDependNode(const CNodePtr &depend_node, const CNodePtr &current_node, int index);

  int CalQuantParam(const CNodePtr &cnode, tensor::TensorPtr &min_value, tensor::TensorPtr &max_value, int index);

 private:
  FuncGraphPtr func_graph_ = nullptr;
};
}  // namespace mindspore::lite::quant
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_GOLDEN_STICK_TRANSFORM_H_
