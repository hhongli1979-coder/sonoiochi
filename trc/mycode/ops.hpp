#include "node.hpp"
#include "cfg.hpp"

namespace NN {
Node *Conv(const ConvConfig &cfg);
Node *Relu(float th_);
Node *Dense(int in, int out,bool has_bias=false);
Node *Input(std::vector<int> dims);
Node *Add();
Node *SoftmaxCrossEntropy();
};  // namespace NN