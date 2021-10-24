#include "ops.hpp"

class ConvRelu : public Node {
 public:
  ConvRelu(std::vector<int> kernel, int channel_out, float th) {
    conv_ = NN::Conv(kernel, channel_out);
    relu_ = NN::Relu(th);
    set_primitive(OP_BLOCK);
    REG(conv_);
    REG(relu_);
  }
  std::vector<VARP *> forward(const std::vector<VARP *> &inputs) override {
    auto x = inputs;
    x = conv_->forward(x);
    x = relu_->forward(x);
    return (x);
  }

 private:
  Node *conv_;
  Node *relu_;
};

class Lenet : public Node {
 public:
  Lenet(std::string name);
  std::vector<VARP *> forward(const std::vector<VARP *> &inputs) override;

 private:
  Node *conv_relu1_;
  Node *conv_relu2_;
  Node *conv_relu3_;
  Node *conv_relu4_;
  Node *ip1_;
  Node *ip2_;
  Node *add_;
};