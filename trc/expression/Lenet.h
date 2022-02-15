#include <vector>
#include <memory>
#include <string>

#include "src/expression/ops.h"
#include "src/expression/net.h"
#include "src/expression/import.h"

using namespace mindspore::lite;



class ConvReluMaxPool : public Net {
 public:
  ConvReluMaxPool(int in_ch, int out_ch, int k,
                  std::string pad_mode);
  std::vector<EXPR *> construct(const std::vector<EXPR *> &input) override;

 private:
  Net *features_ = nullptr;
};

class Lenet5 : public Net {
 public:
  explicit Lenet5(int num_class = 10, int num_channel = 1, bool include_top = true);
  std::vector<EXPR *> construct(const std::vector<EXPR *> &inputs) override;

 private:
  bool include_top_ = false;
  ConvReluMaxPool *conv_relu_pool_1_ = nullptr;
  ConvReluMaxPool *conv_relu_pool_2_ = nullptr;
  Node *fc1_ = nullptr;
  Node *fc2_ = nullptr;
  Node *fc3_ = nullptr;
  Node *flatten_ = nullptr;
};

class ConvRelu : public Net {
 public:
  ConvRelu(const mindspore::ConvConfig &cfg) {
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

class LenetWithLoss : public Lenet {
 public:
  LenetWithLoss() : Lenet("LenetWithLoss") {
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

class Small : public Net {
 public:
  Small() : Net() {
    mindspore::DenseConfig cfg;
    cfg.in_channels_ = 10;
    cfg.out_channels_ = 10;
    fc1_ = NN::Dense(cfg);
    fc2_ = NN::Dense(cfg);
    REG(fc1_);
    REG(fc2_);
  }
  std::vector<EXPR *> construct(const std::vector<EXPR *> &inputs) override {
    auto x = (*fc1_)(inputs);
    auto y = (*fc2_)(x);
    auto sum = add({x[0], y[0]});
    return {sum[0]};
  }

 private:
  Node *fc1_;
  Node *fc2_;
};

class Loop : public Net {
 public:
  Loop() : Net() {
    mindspore::ConvConfig cfg;
    cfg.in_channel_ = 5;
    loop_ = NN::Sequential();
    for (int i = 0; i < 3; i++) {
      auto conv = NN::Conv2D(cfg);
      auto relu = NN::Relu();
      loop_->Add(conv);
      loop_->Add(relu);
    }
    REG(loop_);
  }
  std::vector<EXPR *> construct(const std::vector<EXPR *> &inputs) override { return (*loop_)(inputs); }

 private:
  Node *loop_;
};

class ImportWithLoss : public Net {
 public:
  explicit ImportWithLoss(std::string file_name) : Net("NetWithLoss") {
    Import import;
    net_ = import.ImportMs(file_name);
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
    x = (*loop_)(x);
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
