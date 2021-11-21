#include "src/expression/ops.h"
#include "src/expression/net.h"
#include "src/expression/import.h"

using namespace mindspore::lite;


class ConvRelu : public Net {
 public:
  ConvRelu(const ConvConfig &cfg) {
    conv_ = NN::Conv(cfg);
    relu_ = NN::Relu();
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

class Lenet : public Net {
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


class NetWithLoss: public Net {
  public:
    NetWithLoss(std::string file_name): Net("NetWithLoss") {
      Import import;
      net_ = import.ImportMs(file_name);
      loss_ = NN::SoftmaxCrossEntropy();
      REG(loss_);
      // REG(net_);
    }
  std::vector<EXPR *> construct(const std::vector<EXPR *> &inputs) override {
    EXPR *input = inputs[0];
    EXPR *label = inputs[1];
    auto x = (*net_)({input});
    x = (*loss_)({x[0], label});
    return x;
}
private:
   Node *loss_;
   Net *net_;
};
