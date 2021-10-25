#include "ops.hpp"
#include "params.hpp"

class InputM : public Node {
 public:
  InputM(std::vector<int> dims) : dims_(dims){};

 private:
  std::vector<int> dims_;
};

class ConvM : public Node {
 public:
  ConvM(std::vector<int> kernel, int channel_out) : kernel_(kernel), channel_out_(channel_out) {
    params_={&weight_,&bias_};
  }

 private:
  std::vector<int> kernel_;
  int channel_out_;
};

class ReluM : public Node {
 public:
  ReluM(float th) : th_(th){};

 private:
  float th_;
};
class LinearM : public Node {
 public:
  LinearM(int in, int out) : in_(in), out_(out){
    params_={&weight_, &bias_};
  };

 private:
  int in_;
  int out_;
};


namespace NN {
 Node *Input(std::vector<int> dims) {
  auto i = new InputM(dims);
  i->set_primitive(OP_INPUT);
  return i;
}

Node *Conv(std::vector<int> kernel, int channel_out) {
  auto c = new ConvM(kernel, channel_out);
  c->set_primitive(OP_CONV);
  return c;;
}

Node *Relu(float th) {
  auto r = new ReluM(th);
  r->set_primitive(OP_RELU);
  return r;
}

Node *Linear(int in, int out) {
  auto l = new LinearM(in, out);
  l->set_primitive(OP_LINEAR);
  return l;
}


Node *Add() {
  auto a = new Node();
  a->set_primitive(OP_ADD);
  return a;
}

};  // namespace NN
