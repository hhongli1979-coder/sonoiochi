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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_CLE_STRATEGY_H
#define MINDSPORE_LITE_TOOLS_CONVERTER_CLE_STRATEGY_H

#include <vector>
#include "ir/func_graph.h"

namespace mindspore::lite::quant {
struct ConvWithConv {
  CNodePtr conv1;
  CNodePtr conv2;
};

struct ConvWithDepthWiseConv {
  CNodePtr conv1;
  CNodePtr depth_wise_conv2;
  CNodePtr conv3;
};

class CLEStrategy {
 public:
  explicit CLEStrategy(const FuncGraphPtr &func_graph) : func_graph_(func_graph) {}

  ~CLEStrategy() = default;

  int Run();

 private:
  int ReplaceRelu6ToRelu();
  int FindPatten();
  int WeightEqualization();
  int AbsorbingHighBias();

 private:
  FuncGraphPtr func_graph_;

  std::vector<ConvWithConv> conv_conv_vec;
  std::vector<ConvWithDepthWiseConv> conv_depth_conv_vec;
};
}  // namespace mindspore::lite::quant

#endif  // LITE_CLE_STRATEGY_H
