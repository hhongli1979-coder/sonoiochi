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
#include <iostream>

ConvReluMaxPool::ConvReluMaxPool(int in_ch, int out_ch, int k, std::string pad_mode) : Net() {
  features_ = Sequential();
  if (features_ == nullptr) {
    std::cout << "Cannot allocate features_";
    return;
  }
  REG(features_);

  // Conv definition
  ConvConfig conv_cfg;
  conv_cfg.in_channel_ = in_ch;
  conv_cfg.out_channel_ = out_ch;
  conv_cfg.pad_mode_ = pad_mode;
  conv_cfg.kernel_size_ = {k, k};
  auto conv = Conv2D(conv_cfg);
  if (conv == nullptr) {
    std::cout << "Cannot allocate conv";
    return;
  }
  features_->Add(conv);
  // Relu
  auto relu = Relu();
  if (relu == nullptr) {
    std::cout << "Cannot allocate relu";
    return;
  }
  features_->Add(relu);
  // max pool
  PoolingConfig pool_cfg;
  pool_cfg.kernel_size_ = {2, 2};
  pool_cfg.stride_ = {2, 2};
  pool_cfg.pad_mode_ = pad_mode;
  auto max_pool = MaxPool2D(pool_cfg);
  if (max_pool == nullptr) {
    std::cout << "Cannot allocate max_pool";
    return;
  }
  features_->Add(max_pool);
}
std::vector<Expr *> ConvReluMaxPool::construct(const std::vector<Expr *> &input) {
  auto y = (*features_)(input);
  return y;
}

Lenet5::Lenet5(int num_class, int num_channel, bool include_top) : Net() {
  conv_relu_pool_1_ = new (std::nothrow) ConvReluMaxPool(num_channel, 6, 5, "valid");
  if (conv_relu_pool_1_ == nullptr) {
    std::cout << "Cannot allocate conv_relu_pool_1_";
    return;
  }
  REG(conv_relu_pool_1_);
  conv_relu_pool_2_ = new (std::nothrow) ConvReluMaxPool(6, 16, 5, "valid");
  if (conv_relu_pool_2_ == nullptr) {
    std::cout << "Cannot allocate conv_relu_pool_2_";
    return;
  }
  REG(conv_relu_pool_2_);
  include_top_ = include_top;
  if (include_top_) {
    flatten_ = Flatten();
    if (flatten_ == nullptr) {
      std::cout << "Cannot allocate flatten_";
      return;
    }
    REG(flatten_);

    DenseConfig cfg;
    cfg.in_channels_ = 16 * 5 * 5;
    cfg.out_channels_ = 120;
    cfg.has_bias_ = true;
    fc1_ = Dense(cfg);
    if (fc1_ == nullptr) {
      std::cout << "Cannot allocate fc1_";
      return;
    }
    REG(fc1_);
    cfg.in_channels_ = 120;
    cfg.out_channels_ = 84;
    fc2_ = Dense(cfg);
    if (fc2_ == nullptr) {
      std::cout << "Cannot allocate fc2_";
      return;
    }
    REG(fc2_);
    cfg.in_channels_ = 84;
    cfg.out_channels_ = num_class;
    fc3_ = Dense(cfg);
    if (fc3_ == nullptr) {
      std::cout << "Cannot allocate fc3_";
      return;
    }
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
