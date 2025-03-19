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
static int64_t previousTokenCount = -1;

// Global caches for cos and sin values
static BaseTensorPtr cosCacheNeox = nullptr;
static BaseTensorPtr sinCacheNeox = nullptr;
static BaseTensorPtr cosCache = nullptr;
static BaseTensorPtr sinCache = nullptr;

auto v_neg1 = mindspore::MakeValue<int64_t>(-1) -> cast<mindspore::Int64ImmPtr>();
auto v_0 = mindspore::MakeValue<int64_t>(0) -> cast<mindspore::Int64ImmPtr>();
auto v_1 = mindspore::MakeValue<int64_t>(1) -> cast<mindspore::Int64ImmPtr>();
auto v_2 = mindspore::MakeValue<int64_t>(2) -> cast<mindspore::Int64ImmPtr>();

void InitializeCosSinCache(const BaseTensorPtr &cos_sin_cache) {
  // Split the input cache tensor into two halves
  auto cosSinChunks = mindspore::kernel::pyboost::chunk(cos_sin_cache, v_2, v_neg1);

  // Prepare cosine caches with different repeat strategies
  cosCache = mindspore::kernel::pyboost::repeat_interleave_int(cosSinChunks[0], v_2, v_1, std::nullopt);
  sinCache = mindspore::kernel::pyboost::repeat_interleave_int(cosSinChunks[1], v_2, v_1, std::nullopt);
  auto rep = mindspore::MakeValue<ShapeVector>({1, 2})->cast<mindspore::ValueTuplePtr>();
  cosCacheNeox = mindspore::kernel::pyboost::repeat(cosSinChunks[0], rep);
  sinCacheNeox = mindspore::kernel::pyboost::repeat(cosSinChunks[1], rep);
}

// void npu_rope(const at::Tensor &positions, at::Tensor &query, at::Tensor &key, int64_t head_size, const at::Tensor
// &cos_sin_cache, bool is_neox)
void npu_rope(const BaseTensorPtr &positions, BaseTensorPtr &query, BaseTensorPtr &key, int64_t head_size,
              const BaseTensorPtr &cos_sin_cache, bool is_neox) {
  if (cosCache == nullptr || sinCache == nullptr) {
    InitializeCosSinCache(cos_sin_cache);
  }

  BaseTensorPtr flatPositions = mindspore::kernel::pyboost::flatten_ext(positions, v_0, v_neg1);
  int32_t currentTokenCount = flatPositions->shape()[0];
  BaseTensorPtr cos = is_neox ? mindspore::kernel::pyboost::index_select(cosCacheNeox, v_0, flatPositions)
                              : mindspore::kernel::pyboost::index_select(cosCache, v_0, flatPositions);
  BaseTensorPtr sin = is_neox ? mindspore::kernel::pyboost::index_select(sinCacheNeox, v_0, flatPositions)
                              : mindspore::kernel::pyboost::index_select(sinCache, v_0, flatPositions);

  RopeParam ropeparam;
  ropeparam.rotaryCoeff = is_neox ? 2 : head_size;
  if (sequenceLength == nullptr || currentTokenCount != previousTokenCount) {
    previousTokenCount = currentTokenCount;
    sequenceLength = std::make_shared<Tensor>(static_cast<int32_t>(currentTokenCount));
  }
  BaseTensorPtrList inputs = {query, key, cos, sin, sequenceLength};
  BaseTensorPtrList outputs = {query, key};

  auto op = atb::OpParamCache<RopeParam>::getInstance().getOperation(ropeparam, "Rope");
  MsRunAtbOp(op, inputs, outputs);
}

PYBIND11_MODULE(MS_EXTENSION_NAME, m) {
  m.def("npu_rope", &npu_rope, "Rope", pybind11::arg("positions"), pybind11::arg("query"), pybind11::arg("key"),
        pybind11::arg("head_size"), pybind11::arg("cos_sin_cache"), pybind11::arg("is_neox"));
}
