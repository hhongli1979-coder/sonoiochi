/**
 * Copyright 2024 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "acme/src/core/kernel_register.h"

#include <unordered_map>
#include "acme/src/core/platform/rt_funcs.h"
#include "utils/log/log.h"
#include "utils.h"

namespace mindspore {
namespace acme {
KernelRegister::KernelRegister() {
  Register();
}

void KernelRegister::Register() {
  static const std::unordered_map<const char *, const char *> kKernelMaps = {
  {"matmul_postfusion_func", "ascend910b/MatMulPostFusionMixTactic/matmul_postfusion_mix.o"}};

  void *anyFunc = (void *)getOpKernelsPath;
  std::string opKernelsPath = getOpKernelsPath(anyFunc);

  for (const auto &pair : kKernelMaps) {
    void *binHandle;
    uint32_t bufferSize;
    auto func_name = pair.first;
    auto binPath = joinPaths(opKernelsPath, pair.second);
    char *instr_bin = readBinFile(binPath.c_str(), &bufferSize);
    RtDevBinary_T binary;
    binary.magic = RT_DEV_BINARY_MAGIC_ELF;
    binary.version = 0;
    binary.data = instr_bin;
    binary.length = bufferSize;
    auto ret = RtFuncs::GetInstance().GetRtDevBinaryRegisterFunc()(&binary, &binHandle);
    if (ret != RT_ERROR_NONE) {
      MSOP_LOG(ERROR) << "Dev Binary Register failed. func_name: " << func_name;
      return;
    }
    ret = RtFuncs::GetInstance().GetRtFunctionRegisterFunc()(binHandle, (void *)func_name, func_name, (void *)func_name, 0);
    if (ret != RT_ERROR_NONE) {
      MSOP_LOG(ERROR) << "Function Register failed. func_name: " << func_name;
      return;
    }
  }
}
}  // namespace acme
}  // namespace mindspore
