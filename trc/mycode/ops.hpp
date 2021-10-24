#include "node.hpp"

namespace NN {
Node *Conv(std::vector<int> kernel, int channel_out);
Node *Relu(float th_);
Node *Linear(int in, int out);
Node *Input(std::vector<int> dims);
Node *Add();
};  // namespace NN