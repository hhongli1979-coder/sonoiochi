
#include "Lenet.hpp"
#include "cfg.hpp"

Lenet::Lenet(std::string name) : Node(name) {
  ConvConfig cfg;
  cfg.out_channel_ = 6;
  conv_relu1_ = new ConvRelu(cfg, 0.f);
  cfg.kernel_size_ = {7, 7};
  cfg.in_channel_ = 6;
  cfg.out_channel_ = 12;
  conv_relu2_ = new ConvRelu(cfg, 0.);
  cfg.kernel_size_ = {5, 5};
  cfg.in_channel_ = 12;
  cfg.out_channel_ = 6;
  conv_relu3_ = new ConvRelu(cfg, 0.f);
  conv_relu4_ = new ConvRelu(cfg, 0.f);
  fc1_ = NN::Dense(800, 500);
  fc2_ = NN::Dense(500, 800, true);
  fc1_->weight_.Load("linear1_weight.bin");
  fc1_->bias_.Load("linear2_bias.bin");
  fc2_->Load("linear2.bin");
  auto offset = conv_relu1_->Load("conv_relu.bin");
  offset += conv_relu2_->Load("conv_relu.bin", offset);
  offset += conv_relu2_->Load("conv_relu.bin", offset);
  offset += conv_relu3_->Load("conv_relu.bin", offset);
  offset += conv_relu4_->Load("conv_relu.bin", offset);
  REG(conv_relu1_);
  REG(conv_relu2_);
  REG(conv_relu3_);
  REG(conv_relu4_);
  REG(fc1_);
  REG(fc2_);
}

std::vector<EXPR *> Lenet::construct(const std::vector<EXPR *> &inputs) {
  auto x = inputs;
  x = conv_relu1_->construct(x);
  x = conv_relu2_->construct(x);
  auto y = conv_relu3_->construct(x);
  y = conv_relu4_->construct(y);
  auto const tmp = {x[0], y[0]};
  x = add_->construct(tmp);  // can change to + operator
  y = fc1_->construct(x);
  x = fc2_->construct(y);
  auto res = {x[0], y[0]};
  return (res);
}
