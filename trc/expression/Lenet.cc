#include "Lenet.h"
#include "include/api/cfg.h"
#ifdef _API
#include "include/api/net.h"
#define EXPR Expr
#else
#include "src/expression/ops.h"
#endif

using mindspore::ConvConfig;
using mindspore::DenseConfig;
using mindspore::PoolingConfig;
using mindspore::lite::NN::Conv2D;
using mindspore::lite::NN::Dense;
using mindspore::lite::NN::Flatten;
using mindspore::lite::NN::MaxPool2D;
using mindspore::lite::NN::Relu;
using mindspore::lite::NN::Sequential;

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
std::vector<EXPR *> ConvReluMaxPool::construct(const std::vector<EXPR *> &input) {
  auto y = (*features_)(input);
  return y;
}

Lenet5::Lenet5(int num_class, int num_channel, bool include_top) : Net() {
  conv_relu_pool_1_ = new ConvReluMaxPool(num_channel, 6, 5, "valid");
  conv_relu_pool_2_ = new ConvReluMaxPool(6, 16, 5, "valid");
  REG(conv_relu_pool_1_);
  REG(conv_relu_pool_2_);
  include_top_ = include_top;
  if (include_top_) {
    flatten_ = Flatten();
    DenseConfig cfg;
    cfg.in_channels_ = 16 * 5 * 5;
    cfg.out_channels_ = 120;
    cfg.has_bias_ = true;
    fc1_ = Dense(cfg);
    cfg.in_channels_ = 120;
    cfg.out_channels_ = 84;
    fc2_ = Dense(cfg);
    cfg.in_channels_ = 84;
    cfg.out_channels_ = num_class;
    fc3_ = Dense(cfg);
    REG(fc1_);
    REG(fc2_);
    REG(fc3_);
  }
}
std::vector<EXPR *> Lenet5::construct(const std::vector<EXPR *> &inputs) {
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

// Lenet::Lenet(std::string name) : Net(name) {
//   mindspore::ConvConfig cfg;
//   cfg.out_channel_ = 6;
//   conv_relu1_ = new ConvRelu(cfg);
//   cfg.kernel_size_ = {7, 7};
//   cfg.in_channel_ = 6;
//   cfg.out_channel_ = 12;
//   conv_relu2_ = new ConvRelu(cfg);
//   cfg.kernel_size_ = {5, 5};
//   cfg.in_channel_ = 12;
//   cfg.out_channel_ = 6;
//   conv_relu3_ = new ConvRelu(cfg);
//   conv_relu4_ = new ConvRelu(cfg);
//   fc1_ = NN::Dense(800, 500);
//   fc2_ = NN::Dense(500, 800, true);
//   fc1_->weight()->Load("linear1_weight.bin");
//   fc2_->Load("linear2.bin");
//   auto offset = conv_relu1_->Load("conv_relu.bin");
//   offset += conv_relu2_->Load("conv_relu.bin", offset);
//   offset += conv_relu2_->Load("conv_relu.bin", offset);
//   offset += conv_relu3_->Load("conv_relu.bin", offset);
//   offset += conv_relu4_->Load("conv_relu.bin", offset);
//   REG(conv_relu1_);
//   REG(conv_relu2_);
//   REG(conv_relu3_);
//   REG(conv_relu4_);
//   REG(fc1_);
//   REG(fc2_);
// }

// std::vector<EXPR *> Lenet::construct(const std::vector<EXPR *> &inputs) {
//   auto x = inputs;
//   x = conv_relu1_->construct(x);
//   x = conv_relu2_->construct(x);
//   auto y = conv_relu3_->construct(x);
//   y = (*conv_relu4_)(y);
//   x = add({x[0], y[0]});  // can change to + operator
//   y = fc1_->construct(x);
//   x = fc2_->construct(y);
//   auto res = {x[0], y[0]};
//   return (res);
// }
