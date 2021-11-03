#include "ops.hpp"

class ConvRelu : public Node {
 public:
  ConvRelu(const ConvConfig &cfg, float th) {
    conv_ = NN::Conv(cfg);
    relu_ = NN::Relu(th);
    set_primitive(OP_BLOCK);
    REG(conv_);
    REG(relu_);
  }
  std::vector<EXPR *> construct(const std::vector<EXPR *> &inputs) override {
    auto x = inputs;
    x = conv_->construct(x);
    x = relu_->construct(x);
    return (x);
  }

 private:
  Node *conv_;
  Node *relu_;
};

class Lenet : public Node {
 public:
  Lenet(std::string name);
  std::vector<EXPR *> construct(const std::vector<EXPR *> &inputs) override;

 private:
  Node *conv_relu1_;
  Node *conv_relu2_;
  Node *conv_relu3_;
  Node *conv_relu4_;
  Node *fc1_;
  Node *fc2_;
};


class LenetWithLoss: public Lenet {
  public:
  LenetWithLoss(): Lenet("LenetWithLoss") {
    loss_ = NN::SoftmaxCrossEntropy();
  }
  std::vector<EXPR *> construct(const std::vector<EXPR *> &inputs) override {
    auto x = inputs;
    x = loss_->construct({x[0], x[1]});
    return x;
  }
  private:
  Node *loss_;
};