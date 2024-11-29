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

#ifndef MINDSPORE_OPS_COMMON_INDEX_ENUM_H_
#define MINDSPORE_OPS_COMMON_INDEX_ENUM_H_

namespace mindspore {
namespace ops {
namespace common {
enum AllGatherMatmulInputIndex : size_t {
  kAllGatherMatmulInputInputIndex = 0,
  kAllGatherMatmulInputX2Index,
  kAllGatherMatmulInputGroupIndex,
  kAllGatherMatmulInputWorldSizeIndex,
  kAllGatherMatmulInputBiasIndex,
  kAllGatherMatmulInputGatherIndexIndex,
  kAllGatherMatmulInputGatherOutputIndex,
  kAllGatherMatmulInputCommTurnIndex,
  kAllGatherMatmulInputTransInputIndex,
  kAllGatherMatmulInputTransX2Index,
  kAllGatherMatmulInputNum,
};
enum AllGatherMatmulOutputIndex : size_t {
  kAllGatherMatmulOutputYIndex = 0,
  kAllGatherMatmulOutputGatherOutIndex,
  kAllGatherMatmulOutputNum,
};
enum MatmulReduceScatterInputIndex : size_t {
  kMatmulReduceScatterInputInputIndex = 0,
  kMatmulReduceScatterInputX2Index,
  kMatmulReduceScatterInputGroupIndex,
  kMatmulReduceScatterInputWorldSizeIndex,
  kMatmulReduceScatterInputReduceOpIndex,
  kMatmulReduceScatterInputBiasIndex,
  kMatmulReduceScatterInputCommTurnIndex,
  kMatmulReduceScatterInputTransInputIndex,
  kMatmulReduceScatterInputTransX2Index,
  kMatmulReduceScatterInputNum,
};
enum MatmulReduceScatterOutputIndex : size_t {
  kMatmulReduceScatterOutputYIndex = 0,
  kMatmulReduceScatterOutputNum,
};
}  // namespace common
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_OPS_COMMON_INDEX_ENUM_H_
