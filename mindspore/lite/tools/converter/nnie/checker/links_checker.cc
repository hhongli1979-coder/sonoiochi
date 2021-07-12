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

#include "checker/links_checker.h"
#include <vector>
#include <unordered_map>
#include <string>

namespace mindspore {
namespace lite {
std::unordered_map<std::string, std::vector<std::string>> UnsupportedCascadeMap = {
  {"Conv2DFusion", {"LSTM", "MatMul"}},
  {"Conv2dTransposeFusion", {"LSTM", "MatMul"}},
  {"AvgPoolFusion", {"LSTM", "MatMul"}},
  {"MaxPoolFusion", {"LSTM", "MatMul"}},
  {"LRN", {"LSTM", "MatMul"}},
  {"BatchNorm", {"LSTM", "MatMul"}},
  {"ScaleFusion", {"LSTM", "MatMul"}},
  {"Eltwise", {"LSTM", "MatMul"}},
  {"Activation", {"LSTM", "MatMul"}},
  {"Abs", {"LSTM", "MatMul"}},
  {"Elu", {"LSTM", "MatMul"}},
  {"PReLUFusion", {"LSTM", "MatMul"}},
  {"Softmax", {"LSTM", "MatMul"}},
  {"ExpFusion", {"LSTM", "MatMul"}},
  {"Log", {"LSTM", "MatMul"}},
  {"Reshape", {"LSTM", "MatMul"}},
  {"Flatten", {"LSTM", "MatMul"}},
  {"Split", {"LSTM", "MatMul"}},
  {"SliceFusion", {"LSTM", "MatMul"}},
  {"Concat", {"LSTM", "MatMul"}},
  {"PowFusion", {"LSTM", "MatMul"}},
  {"ReduceFusion", {"LSTM", "MatMul"}},
  {"ROIPooling", {"LSTM", "ROIPooling", "MatMul"}},
  {"L2NormalizeFusion", {"LSTM", "MatMul"}},
  {"Resize", {"LSTM", "MatMul"}},
  {"Transpose", {"LSTM", "MatMul"}},
  {"FullConnection",
   {"Conv2DFusion", "Conv2dTransposeFusion", "AvgPoolFusion", "MaxPoolFusion", "LRN", "LSTM", "ReduceFusion",
    "ROIPooling", "Transpose", "MatMul"}},
  {"MatMul",
   {"Conv2DFusion",
    "Conv2dTransposeFusion",
    "AvgPoolFusion",
    "MaxPoolFusion",
    "LRN",
    "BatchNorm",
    "ScaleFusion",
    "Eltwise",
    "Activation",
    "Elu",
    "PReLUFusion",
    "LSTM",
    "Softmax",
    "ExpFusion",
    "Log",
    "Reshape",
    "Flatten",
    "Split",
    "SliceFusion",
    "Concat",
    "PowFusion",
    "ReduceFusion",
    "ROIPooling",
    "Transpose",
    "L2NormalizeFusion",
    "Resize",
    "MatMul",
    "Abs"}},
  {"LSTM",
   {"Conv2DFusion",
    "Conv2dTransposeFusion",
    "AvgPoolFusion",
    "MaxPoolFusion",
    "LRN",
    "BatchNorm",
    "ScaleFusion",
    "Eltwise",
    "LSTM",
    "Softmax",
    "ExpFusion",
    "Log",
    "Reshape",
    "Flatten",
    "Split",
    "SliceFusion",
    "Concat",
    "PowFusion",
    "ReduceFusion",
    "Transpose",
    "L2NormalizeFusion",
    "Resize",
    "MatMul",
    "ROIPooling"}}};

std::vector<std::string> GetUnsupportedLinks(const std::string &key) {
  auto iter = UnsupportedCascadeMap.find(key);
  if (iter != UnsupportedCascadeMap.end()) {
    return iter->second;
  }
  return {};
}

bool CheckLinks(const std::string &front, const std::string &back) {
  auto unsupportedLinks = GetUnsupportedLinks(front);
  if (unsupportedLinks.empty()) {
    return true;
  } else {
    if (std::any_of(unsupportedLinks.begin(), unsupportedLinks.end(),
                    [&back](const std::string &type) { return type == back; })) {
      return false;
    }
  }
  return true;
}
}  // namespace lite
}  // namespace mindspore
