#include "module.hpp"

namespace NN {
ModuleIns *Conv(std::vector<int> kernel, int channel_out);
ModuleIns *Relu(float th_);
ModuleIns *Linear(int in, int out);
ModuleIns *Input(std::vector<int> dims);
};  // namespace NN