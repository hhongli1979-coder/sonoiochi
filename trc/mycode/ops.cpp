#include "ops.hpp"
#include "params.hpp"
#include "cfg.hpp"

ConvM::ConvM(const ConvConfig &cfg) {
    in_channel_=cfg.in_channel_,
        out_channel_=cfg.out_channel_,
        kernel_size_=cfg.kernel_size_,
        stride_=cfg.stride_,
        pad_mode_=cfg.pad_mode_,
        padding_ =cfg.padding_,
    diletion_=cfg.diletion_;
    has_bias_=cfg.has_bias_;
    group_ = cfg.group_;
    params_.push_back(&weight_);
    if (cfg.has_bias_) params_.push_back(&bias_);
  }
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
