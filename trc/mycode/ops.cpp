#include "ops.hpp"
#include "params.hpp"
#include "cfg.hpp"

class InputM : public Node {
 public:
  InputM(std::vector<int> dims) : dims_(dims){};

 private:
  std::vector<int> dims_;
};

class ConvM : public Node {
 public:
  ConvM(const ConvConfig &cfg)
      : in_channel_(cfg.in_channel_),
        out_channel_(cfg.out_channel_),
        kernel_size_(cfg.kernel_size_),
        stride_(cfg.stride_),
        pad_mode_(cfg.pad_mode_),
        padding_(cfg.padding_),
        diletion_(cfg.diletion_),
        has_bias_(cfg.has_bias_) {
    params_.push_back(&weight_);
    if (cfg.has_bias_) params_.push_back(&bias_);
  }

 private:
  int in_channel_;
  int out_channel_;
  std::vector<int> kernel_size_;
  std::vector<int> stride_;
  std::string pad_mode_;
  std::vector<int> padding_;
  std::vector<int> diletion_;
  int group;
  bool has_bias_;
};

class ReluM : public Node {
 public:
  ReluM(float th) : th_(th){};

 private:
  float th_;
};
class DenseM : public Node {
 public:
  DenseM(int in, int out, bool has_bias) : in_(in), out_(out), has_bias_(has_bias) {
    params_.push_back(&weight_);
    if (has_bias) params_.push_back(&bias_);
  };

 private:
  int in_;
  int out_;
  bool has_bias_;
};

class SoftmaxCrossEntropyM : public Node {
 public:
  SoftmaxCrossEntropyM() {}
};

namespace NN {
Node *Input(std::vector<int> dims) {
  auto i = new InputM(dims);
  i->set_primitive(OP_INPUT);
  return i;
}

Node *Conv(const ConvConfig &cfg) {
  auto c = new ConvM(cfg);
  c->set_primitive(OP_CONV);
  return c;
  ;
}

Node *Relu(float th) {
  auto r = new ReluM(th);
  r->set_primitive(OP_RELU);
  return r;
}

Node *Dense(int in, int out, bool has_bias) {
  auto l = new DenseM(in, out, has_bias);
  l->set_primitive(OP_DENSE);
  return l;
}

Node *Add() {
  auto a = new Node();
  a->set_primitive(OP_ADD);
  return a;
}

Node *SoftmaxCrossEntropy() {
  auto s = new SoftmaxCrossEntropyM();
  s->set_primitive(OP_SOFTMAXCE);
  return s;
}

};  // namespace NN
