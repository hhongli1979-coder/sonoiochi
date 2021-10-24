
#include "Lenet.hpp"

Lenet::Lenet(std::string name): Node(name) {
  conv_relu1_ = new ConvRelu({5, 5}, 5, 0.);
  conv_relu2_ =new ConvRelu({5, 5}, 5, 0.);
  conv_relu3_ = new ConvRelu({5, 5}, 5, 0.);
  conv_relu4_ = new ConvRelu({5, 5}, 5, 0.);
  ip1_ = NN::Linear(800, 500);
  ip2_ = NN::Linear(500, 10);
  add_ = NN::Add();
  REG(conv_relu1_);
  REG(conv_relu2_);
  REG(conv_relu3_);
  REG(conv_relu4_);
  REG(ip1_);
  REG(ip2_);
  REG(add_);
}

std::vector<VARP *> Lenet::forward(const std::vector<VARP *> &inputs) {
  auto x = inputs;
  x = conv_relu1_->forward(x);
  x = conv_relu2_->forward(x);
  auto y=x;
  x = conv_relu3_->forward(x);
  x = conv_relu4_->forward(x);
  auto const tmp = {x[0],y[0]};
  x= add_->forward(tmp); // can change to + operator
  x = ip1_->forward(x);
  x = ip2_->forward(x);
  return (x);
}
