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

#ifndef MINDSPORE_LITE_SRC_EXPRESSION_CFG_H_
#define MINDSPORE_LITE_SRC_EXPRESSION_CFG_H_

#include <vector>
#include <string>
namespace mindspore {
namespace lite {

class ConvConfig {
 public:
  void Reset();
  int in_channel_ = 3;
  int out_channel_ = 3;
  std::vector<int64_t> kernel_size_ = {3, 3};
  std::vector<int64_t> stride_ = {1, 1};
  std::string pad_mode_ = "normal";
  std::vector<int64_t> padding_ = {0, 0, 0, 0};
  std::vector<int64_t> diletion_ = {1L, 1L};
  int group_ = 1;
  std::string weight_init_ = "normal";
};
}  // namespace expression
}  // namespace mindspore
#endif  // MINDSPORE_LITE_SRC_EXPRESSION_CFG_H_
