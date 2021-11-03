#ifndef __OPS_HPP__
#define __OPS_HPP__

#include "node.hpp"
#include "cfg.hpp"

class InputM : public Node {
 public:
  InputM(std::vector<int> dims) : dims_(dims){}

 private:
  std::vector<int> dims_;
};

class ConvM : public Node {
 public:
  ConvM(const ConvConfig &cfg);
  int in_channel_;
  int out_channel_;
  std::vector<int64_t> kernel_size_;
  std::vector<int64_t> stride_;
  std::string pad_mode_;
  std::vector<int64_t> padding_;
  std::vector<int64_t> diletion_;
  int group_;
  std::string weight_init_;
  Params weight() {return weight_;}
 private:
 Params weight_;
};

class ReluM : public Node {
 public:
  ReluM(float th) : th_(th){};

 private:
  float th_;
};
class DenseM : public Node {
 public:
  DenseM(int in, int out, bool has_bias) : in_(in), out_(out) {
    params_.push_back(&weight_);
  };
 Params weight() override {return weight_;} 
 private:
  Params weight_;
  int in_;
  int out_;
};

class SoftmaxCrossEntropyM : public Node {
 public:
  SoftmaxCrossEntropyM() {}
};



namespace NN {
Node *Conv(const ConvConfig &cfg);
Node *Relu(float th_);
Node *Dense(int in, int out,bool has_bias=false);
Node *Input(std::vector<int> dims);
Node *Add();
Node *SoftmaxCrossEntropy();
};  // namespace NN

#endif // __OPS_HPP__
