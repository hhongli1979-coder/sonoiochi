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

#include "kernel/cpu/arm/quantization/quantize.h"

namespace mindspore::kernel {
QuantArg::~QuantArg() {
  delete input_zero_point_;
  delete input_scale_;
  delete weight_zero_point_;
  delete weight_scale_;
  delete output_zero_point_;
  delete output_scale_;
  delete real_multiplier_;
}

QuantConcatParam::~QuantConcatParam() {
  delete output_shape_;
  free(input_sizes_);
  for (size_t i = 0; i < input_num_; i++) {
    free(*(input_shapes_ + i));
  }
  delete inputs_scale_;
  delete inputs_zp_;
}
}  // namespace mindspore::kernel