#include <vector>
#include <string>
#include "ms_extension/common/tensor.h"
#include "frontend/operator/custom/func_register.h"

std::vector<ms::Tensor> AutoInfer(std::string op_name, std::vector<void *> inputs) {
  using FuncType = std::vector<ms::Tensor> (*)(ms::Tensor, ms::Tensor);
  auto func_ptr = ms::graph::get_function_ptr<FuncType>(op_name);
  MS_EXCEPTION_IF_NULL(func_ptr);
  ms::Tensor *input0 = static_cast<ms::Tensor *>(inputs[0]);
  ms::Tensor *input1 = static_cast<ms::Tensor *>(inputs[1]);
  auto out_ms_tensor = func_ptr(*input0, *input1);
  return out_ms_tensor;
}

