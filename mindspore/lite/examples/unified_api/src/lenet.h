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

#ifndef MINDSPORE_LITE_EXAMPLES_UNIFIED_API_SRC_LENET_H_
#define MINDSPORE_LITE_EXAMPLES_UNIFIED_API_SRC_LENET_H_

#include <vector>
#include <memory>
#include <string>
#include "include/api/cfg.h"
#include "include/api/net.h"

using mindspore::ConvConfig;
using mindspore::DenseConfig;
using mindspore::Expr;
using mindspore::Net;
using mindspore::Node;
using mindspore::PoolingConfig;
using mindspore::NN::Conv2D;
using mindspore::NN::Dense;
using mindspore::NN::Flatten;
using mindspore::NN::MaxPool2D;
using mindspore::NN::Relu;
using mindspore::NN::Sequential;

class ConvReluMaxPool : public Net {
 public:
  ConvReluMaxPool(int in_ch, int out_ch, int k, std::string pad_mode);
  std::vector<Expr *> construct(const std::vector<Expr *> &input) override;

 private:
  Net *features_ = nullptr;
};

class Lenet5 : public Net {
 public:
  explicit Lenet5(int num_class = 10, int num_channel = 1, bool include_top = true);
  std::vector<Expr *> construct(const std::vector<Expr *> &inputs) override;

 private:
  bool include_top_ = false;
  ConvReluMaxPool *conv_relu_pool_1_ = nullptr;
  ConvReluMaxPool *conv_relu_pool_2_ = nullptr;
  Node *fc1_ = nullptr;
  Node *fc2_ = nullptr;
  Node *fc3_ = nullptr;
  Node *flatten_ = nullptr;
};
#endif  // MINDSPORE_LITE_EXAMPLES_UNIFIED_API_SRC_LENET_H_
