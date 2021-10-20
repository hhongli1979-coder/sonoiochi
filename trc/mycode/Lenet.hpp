#include "ops.hpp"

class ConvRelu : public Module {
 public:
  ConvRelu(std::vector<int> kernel, int channel_out, float th) {
    conv_ = NN::Conv(kernel, channel_out);
    relu_ = NN::Relu(th);
    set_primitive(OP_BLOCK);
    REG(conv_);
    REG(relu_);
  }
  std::vector<VARP *> construct(const std::vector<VARP *> &inputs) override {
    auto x = inputs;
    x = conv_->forward(x);
    x = relu_->forward(x);
    return (x);
  }

 private:
  ModuleIns *conv_;
  ModuleIns *relu_;
};

class Lenet : public Module {
 public:
  Lenet(std::string name);
  std::vector<VARP *> construct(const std::vector<VARP *> &inputs);

 private:
  ModuleIns *conv_relu_;
  ModuleIns *ip1_;
  ModuleIns *ip2_;
};