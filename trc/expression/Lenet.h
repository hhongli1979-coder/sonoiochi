#include "src/expression/ops.h"
#include "src/expression/net.h"
#include "src/expression/import.h"

using namespace mindspore::lite;


class ConvRelu : public Net {
 public:
  ConvRelu(const ConvConfig &cfg) {
    conv_ = NN::Conv2D(cfg);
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

class Small: public Net {
  public:
  Small(): Net() {
    fc1_ = NN::Dense(10,10);
    fc2_ = NN::Dense(10,10);
    REG(fc1_);
    REG(fc2_);
  }
  std::vector<EXPR *> construct(const std::vector<EXPR *> &inputs) override {
    auto x = (*fc1_)(inputs);
    auto y = (*fc2_)(x);
    auto sum = add({x[0],y[0]});
    return {sum[0]};
  }
  private:
   Node *fc1_;
   Node *fc2_;
};


class Loop: public Net {
  public:
  Loop() : Net() {
  ConvConfig cfg;
  cfg.in_channel_=5;
  loop_ = NN::Sequential();
  for (int i=0; i< 3; i++) {
   auto conv=NN::Conv2D(cfg);
   auto relu=NN::Relu();
   loop_->Add(conv);
   loop_->Add(relu);
  }
  REG(loop_);
  }
  std::vector<EXPR *> construct(const std::vector<EXPR *> &inputs) override {
     return (*loop_)(inputs);
  }
 private:
  Node *loop_;
};

class ImportWithLoss: public Net {
  public:
    explicit ImportWithLoss(std::string file_name): Net("NetWithLoss") {
      Import import;
      net_ = import.ImportMs(file_name).release();
      loop_ = new Loop();
      small_ = new Small();
      loss_ = NN::SoftmaxCrossEntropy();
      REG(loss_);
      REG(loop_);
      REG(small_);
      REG(net_);
    }
  std::vector<EXPR *> construct(const std::vector<EXPR *> &inputs) override {
    EXPR *input = inputs[0];
    EXPR *label = inputs[1];
    auto x = (*net_)({input});
    x=  (*loop_)(x);
    x = (*small_)(x);
    x = (*loss_)({x[0], label});
    return x;
}
  Net *small_;
private:
   Node *loss_;
   Net *net_;
   Net *loop_;
};
