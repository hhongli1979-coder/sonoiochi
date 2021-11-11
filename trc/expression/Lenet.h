#include "src/expression/ops.h"

using namespace mindspore::lite;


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
    REG(loss_);
  }
  std::vector<EXPR *> construct(const std::vector<EXPR *> &inputs) override {
    EXPR *input = inputs[0];
    EXPR *label = inputs[1];
    auto x = Lenet::construct({input});
    x = loss_->construct({x[0], label});
    return x;
  }
  private:
  Node *loss_;
};
