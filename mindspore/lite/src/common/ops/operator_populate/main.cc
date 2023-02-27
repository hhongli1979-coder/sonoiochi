#include "executor.h"
#include <vector>
#include "core/ops/assert.h"
#include "core/ops/add.h"

int main() {
  auto context = std::make_shared<mindspore::Context>();
  auto device_info = std::make_shared<mindspore::CPUDeviceInfo>();
  context->MutableDeviceInfo().push_back(device_info);
  std::vector<float> input_data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
  mindspore::MSTensor tensor0("x", mindspore::DataType::kNumberTypeFloat32, {1, 1, 1, 8}, input_data.data(),
                              8 * sizeof(float));
  mindspore::MSTensor tensor1("y", mindspore::DataType::kNumberTypeFloat32, {1, 1, 1, 8}, input_data.data(),
                              8 * sizeof(float));

  std::vector<mindspore::MSTensor> inputs;
  std::vector<mindspore::MSTensor> outputs;
  inputs.push_back(tensor0);
  inputs.push_back(tensor1);

  auto op = std::make_shared<mindspore::ops::Add>();
  mindspore::Executor executor;
  auto ret = executor.Build(op, inputs, context);
  std::cout << "000000 build success";
  if (ret != 0) {
    return ret;
  }
  ret = executor.Run(inputs, &outputs);
  if (ret != 0) {
    return ret;
  }
  std::cout << "000000 run success";
  return 1;
}