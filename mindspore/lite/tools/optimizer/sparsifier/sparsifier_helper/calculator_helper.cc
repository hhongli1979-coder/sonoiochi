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

#include <include/errorcode.h>
#include "calculator_helper.h"
namespace mindspore {
namespace opt {
MemoryHelper &CalculatorHelper::memory_helper_ = MemoryHelper::get_instance();
void CalculatorHelper::CalculateBasic() {
// calculate teacher mean variance
  memory_helper_.teacher_weight_mean_ = 0;
  memory_helper_.teacher_weight_variance_ = 0;
}
void CalculatorHelper::CalculateThreshold() {
  memory_helper_.threshold_ = 0;
}
void CalculatorHelper::RecorrectWeights() {

}
}  // namespace opt
}  // namespace mindspore