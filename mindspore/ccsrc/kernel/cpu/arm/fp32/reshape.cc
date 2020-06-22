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

#include "kernel/cpu/arm/fp32/reshape.h"

namespace mindspore::kernel {
bool ReshapeCPUKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                              const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  auto input_ptr = reinterpret_cast<float *>(inputs.at(0)->addr);
  auto output_ptr = reinterpret_cast<float *>(outputs.at(0)->addr);
  size_t data_size = inputs.at(0)->size;
  Reshape(input_ptr, output_ptr, data_size);

  return true;
}
}  // namespace mindspore::kernel
