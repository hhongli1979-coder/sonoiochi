/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/infer_data_slice/infer_func_map.h"
#include <vector>
#include "ir/primitive.h"
#include "ir/anf.h"
#include "include/common/utils/anfalgo.h"
#include "utils/hash_map.h"
#include "ops/core_ops.h"

namespace mindspore {
namespace opt {
PrimInferSliceFuncMap &GetPrimInferSliceFuncMap() {
  static PrimInferSliceFuncMap prim_infer_slice_func_map{
    // elewise ops
    {prim::kPrimRelu, ElewiseOneInOneOutInferSliceFunc},
    {prim::kPrimReluV2, ElewiseOneInTwoOutInferSliceFunc},
    {prim::kPrimCast, ElewiseOneInOneOutInferSliceFunc},
    // nn ops
    {prim::kPrimConv2D, Conv2dInferSliceFunc},
  };
  return prim_infer_slice_func_map;
}

InferSliceFunc GetInferSliceFunc(const CNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  auto prim = common::AnfAlgo::GetCNodePrimitive(node);
  MS_EXCEPTION_IF_NULL(prim);
  auto iter = GetPrimInferSliceFuncMap().find(prim);
  if (iter == GetPrimInferSliceFuncMap().end()) {
    return nullptr;
  }
  return iter->second;
}
}  // namespace opt
}  // namespace mindspore
