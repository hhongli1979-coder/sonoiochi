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

#ifndef MINDSPORE_CCSRC_PIPELINE_JIT_INFERENCE_H_
#define MINDSPORE_CCSRC_PIPELINE_JIT_INFERENCE_H_

#include "ir/tensor.h"

namespace mindspore {
// namespace to support inference definition
namespace inference {
void SwapCache(const tensor::TensorPtr &host, const tensor::TensorPtr &device, const tensor::TensorPtr &block_mapping,
               const bool &device_to_host);
void StrideSliceCache(const tensor::TensorPtr &device, const tensor::TensorPtr &begin, const tensor::TensorPtr &end,
                      const tensor::TensorPtr &dst_index, const tensor::TensorPtr &batch_index);
}  // namespace inference
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PIPELINE_JIT_INFERENCE_H_
