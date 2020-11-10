/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#include "backend/kernel_compiler/cpu/sgd_cpu_kernel.h"
#include "backend/kernel_compiler/cpu/mkldnn/mkl_kernel_engine.h"
#include "runtime/device/cpu/cpu_device_address.h"
#include "utils/ms_utils.h"

int superlog(const char* fmt, ...)
{
    FILE* fp = NULL;
    fopen_s(&fp, "./0000.log.txt", "a+");
    va_list args;   
    va_start(args, fmt);
    int result = vfprintf(fp, fmt, args);
    va_end(args);
    fflush(fp);
    fclose(fp);
    return result;
}

namespace mindspore {
namespace kernel {
void SGDCPUKernel::InitKernel(const CNodePtr & /*kernel_node*/) {}

bool SGDCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                    const std::vector<kernel::AddressPtr> & /*workspace*/,
                                    const std::vector<kernel::AddressPtr> & /*outputs*/) {
  if (inputs.size() < 6) {
    MS_LOG(EXCEPTION) << "error input output size!";
  }
  if (inputs[0]->size != inputs[1]->size) {    //issue: all are 0.0, it looks this is a bug.
    MS_LOG(EXCEPTION) << "error input data size!";
  }
  auto weight = reinterpret_cast<float *>(inputs[0]->addr);  //weight
  auto gradient = reinterpret_cast<float *>(inputs[1]->addr);  //gradient
  float learning_rate = reinterpret_cast<float *>(inputs[2]->addr)[0];   //learning_rate
  ////float accum = reinterpret_cast<float *>(inputs[3]->addr)[0];  //?? accum init_default=0, not used
  //float momentum = reinterpret_cast<float *>(inputs[4]->addr)[0];   //momentum
  ////float stat = reinterpret_cast<float *>(inputs[5]->addr)[0];  //?? stat init_default=1, not used

  size_t elem_num = inputs[0]->size / sizeof(float);
  for (size_t i = 0; i < elem_num; ++i) {
    weight[i] -= gradient[i] * learning_rate;
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
