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

#ifndef MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFIER_HELPER_CALCULATOR_HELPER_H_
#define MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFIER_HELPER_CALCULATOR_HELPER_H_
#include "memory_helper.h"
namespace mindspore {
namespace opt {
class CalculatorHelper {
 public:
  CalculatorHelper() = default;
  ~CalculatorHelper() = default;
  static void CalculateSparsify();
  static void WeightUpdate();
  static void Adam(const std::string &node_name, const std::vector<float> &weight_partial_vec, const std::vector<float> &bias_partial);
  static double Quantile(const Vector<float> &data, const double &q);
  static double Mean(const Vector<float> &data);
  static double Stddev(const Vector<float> &data, const double &mean);
 private:
  static MemoryHelper &memory_helper_;
};

}  // namespace opt
}  // namespace mindspore

#endif //MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFIER_HELPER_CALCULATOR_HELPER_H_
