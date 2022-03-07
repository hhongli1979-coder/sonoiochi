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

#include "src/lenet.h"

constexpr int kC120 = 120;
constexpr int kC84 = 84;

ConvReluMaxPool::ConvReluMaxPool(int in_ch, int out_ch, int k, std::string pad_mode) : Net() {
  features_ = Sequential();
  // Conv definition
  ConvConfig conv_cfg;
  conv_cfg.in_channel_ = in_ch;
  conv_cfg.out_channel_ = out_ch;
  conv_cfg.pad_mode_ = pad_mode;
  conv_cfg.kernel_size_ = {k, k};
  auto conv = Conv2D(conv_cfg);
  features_->Add(conv);
  // Relu
  auto relu = Relu();
  features_->Add(relu);
  // max pool
  PoolingConfig pool_cfg;
  pool_cfg.kernel_size_ = {2, 2};
  pool_cfg.stride_ = {2, 2};
  pool_cfg.pad_mode_ = pad_mode;
  auto max_pool = MaxPool2D(pool_cfg);
  features_->Add(max_pool);

  REG(features_);
}
std::vector<Expr *> ConvReluMaxPool::construct(const std::vector<Expr *> &input) {
  auto y = (*features_)(input);
  return y;
}

Lenet5::Lenet5(int num_class, int num_channel, bool include_top) : Net() {
  conv_relu_pool_1_ = new ConvReluMaxPool(num_channel, C6NUM, C5NUM, "valid");
  conv_relu_pool_2_ = new ConvReluMaxPool(C6NUM, C16NUM, C5NUM, "valid");
  REG(conv_relu_pool_1_);
  REG(conv_relu_pool_2_);
  include_top_ = include_top;
  if (include_top_) {
    flatten_ = Flatten();
    DenseConfig cfg;
    cfg.in_channels_ = C16NUM * C5NUM * C5NUM;
    cfg.out_channels_ = kC120;
    cfg.has_bias_ = true;
    fc1_ = Dense(cfg);
    cfg.in_channels_ = kC120;
    cfg.out_channels_ = kC84;
    fc2_ = Dense(cfg);
    cfg.in_channels_ = kC84;
    cfg.out_channels_ = num_class;
    fc3_ = Dense(cfg);
    REG(flatten_);
    REG(fc1_);
    REG(fc2_);
    REG(fc3_);
  }
}
std::vector<Expr *> Lenet5::construct(const std::vector<Expr *> &inputs) {
  auto x = (*conv_relu_pool_1_)(inputs);
  x = (*conv_relu_pool_2_)(x);
  if (include_top_) {
    x = (*flatten_)(x);
    x = (*fc1_)(x);
    x = (*fc2_)(x);
    x = (*fc3_)(x);
  }
  return x;
}
