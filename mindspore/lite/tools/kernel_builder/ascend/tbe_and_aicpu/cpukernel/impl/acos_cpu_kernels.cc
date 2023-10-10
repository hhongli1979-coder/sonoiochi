
/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2021. All rights reserved.
 * Description: implement of AcosCpu
 */
#include "./acos_cpu_kernels.h"
#include <cmath>

namespace {
const char *ACOS_CPU = "AcosCpu";
}

namespace aicpu {
uint32_t AcosCpuCpuKernel::Compute(CpuKernelContext &ctx) {
  Tensor *input = ctx.Input(0);
  Tensor *output = ctx.Output(0);

  if (input == nullptr || output == nullptr) {
    return -1;
  }

  DataType inputType = input->GetDataType();
  switch (inputType) {
    case DT_FLOAT:
      if (!ComputeResult<float>(*input, output)) {
        return -1;
      }
      break;
    case DT_DOUBLE:
      if (!ComputeResult<double>(*input, output)) {
        return -1;
      }
      break;
    default:
      return -1;
  }
  return 0;
}

template <typename T>
bool AcosCpuCpuKernel::ComputeResult(const Tensor &input, Tensor *output) {
  auto inputData = reinterpret_cast<T *>(input.GetData());
  auto outputData = reinterpret_cast<T *>(output->GetData());
  if (inputData == nullptr || outputData == nullptr) {
    return false;
  }
  auto num = input.NumElements();
  for (int64_t i = 0; i < num; i++) {
    outputData[i] = std::acos(inputData[i]);
  }
  return true;
}
REGISTER_CPU_KERNEL(ACOS_CPU, AcosCpuCpuKernel);
}  // namespace aicpu
