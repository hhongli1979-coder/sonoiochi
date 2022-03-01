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

#include "src/expression/cfg.h"

namespace mindspore {
namespace lite {
void ConvConfig::Reset() {
  in_channel_ = C3NUM;
  out_channel_ = C3NUM;
  kernel_size_ = {C3NUM, C3NUM};
  stride_ = {C1NUM, C1NUM};
  pad_mode_ = Pad_same;
  padding_ = {0, 0, 0, 0};
  dilation_ = {1, 1};
  group_ = 1;
  weight_init_ = "normal";
  bias_init_ = "zero";
  has_bias = false;
}
}  // namespace lite
}  // namespace mindspore
