
#include "Lenet.hpp"

Lenet::Lenet(std::string name): Module(name) {
  auto conv_relu = new ConvRelu({5, 5}, 5, 0.);
  conv_relu_ = conv_relu->Init();
  ip1_ = NN::Linear(800, 500);
  ip2_ = NN::Linear(500, 10);
  REG(conv_relu_);
  REG(ip1_);
  REG(ip2_);
}

std::vector<VARP *> Lenet::construct(const std::vector<VARP *> &inputs) {
  auto x = inputs;
  x = conv_relu_->forward(x);
  x = ip1_->forward(x);
  x = conv_relu_->forward(x);
  x = ip2_->forward(x);
  return (x);
}
