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
#include "nnacl/op_base.h"

namespace mindspore {
namespace lite {

class ConvConfig {
 public:
  ConvConfig() { Reset(); }
  void Reset();
  int in_channel_ = 3;
  int out_channel_ = 3;
  std::vector<int64_t> kernel_size_;
  std::vector<int64_t> stride_;
  PadMode pad_mode_;
  std::vector<int64_t> padding_;
  std::vector<int64_t> dilation_;
  int group_;
  bool has_bias;
  std::string weight_init_;

 private:
  std::string bias_init_ = "zeros";
  std::string data_format;
  bool transposed = false;
};

class AdamConfig {
 public:
  float learning_rate_ = 1e-3;
  float beta1_ = 0.9;
  float beta2_ = 0.999;
  float eps_ = 1e-08;
  bool use_nesterov_ = false;

 private:
  float weight_decay_ = 0.f;
  float loss_scale_ = 1;
};

class DenseConfig {
 public:
  int in_channels_;
  int out_channels_;
  bool has_bias_ = false;

 private:
  std::string weight_init_ = "normal";
  std::string bias_init_ = "zeros";
  std::string activation_ = "none";
};

}  // namespace lite
}  // namespace mindspore
#endif  // MINDSPORE_LITE_SRC_EXPRESSION_CFG_H_
