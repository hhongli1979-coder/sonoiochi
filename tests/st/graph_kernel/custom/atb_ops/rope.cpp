/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "ms_extension.h"
#include "atb_common.h"

using RopeParam = atb::infer::RopeParam;

static BaseTensorPtr sequenceLength = nullptr;
static int64_t previousTokenCount = 0;

// void npu_rope(const at::Tensor &positions, at::Tensor &query, at::Tensor &key, int64_t head_size, const at::Tensor
// &cos_sin_cache, bool is_neox)
void npu_rope(const BaseTensorPtr &positions, BaseTensorPtr &query, BaseTensorPtr &key, int64_t head_size,
              const BaseTensorPtr &cos_sin_cache, bool is_neox) {
  // TODO: preprocess for sin and cos
  // ...

  RopeParam ropeparam;
  ropeparam.rotaryCoeff = is_neox ? 2 : head_size;
  auto currentTokenCount = std::accumulate(positions->shape().begin(), positions->shape().end(),
                                           static_cast<int64_t>(1), std::multiplies<int64_t>());
  if (sequenceLength == nullptr || currentTokenCount != previousTokenCount) {
    previousTokenCount = currentTokenCount;
    sequenceLength = std::make_shared<Tensor>(static_cast<int32_t>(currentTokenCount));
  }
  BaseTensorPtrList inputs = {query, key, cos, sin, sequenceLength};
  BaseTensorPtrList outputs = {query, key};

  atb::Operation *op = nullptr;
  auto st = atb::CreateOperation(ropeparam, &op);
  MsRunAtbOp(op, inputs, outputs);
}

PYBIND11_MODULE(MS_EXTENSION_NAME, m) { m.def("npu_rope", &npu_rope, "Rope"); }
