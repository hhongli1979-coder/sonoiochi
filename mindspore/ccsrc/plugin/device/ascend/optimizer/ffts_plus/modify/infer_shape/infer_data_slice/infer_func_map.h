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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_INFER_FUNC_MAP_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_INFER_FUNC_MAP_H_

#include <vector>
#include <map>
#include "ir/primitive.h"
#include "ir/anf.h"
#include "utils/hash_map.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/infer_data_slice/infer_functions.h"

namespace mindspore {
namespace opt {
#define MS_FFTS_CHECK_OUTRANGE(vec, index)                                                                         \
  do {                                                                                                             \
    if ((index) >= (vec).size()) {                                                                                 \
      MS_LOG(EXCEPTION) << "Index out of range! Got vec size[" << (vec).size() << "] and index[" << index << "]."; \
    }                                                                                                              \
  } while (0)

#define MS_FFTS_SLICE_INDEX_CHECK(slices, index, node)                                                            \
  do {                                                                                                            \
    if ((slices).find(index) == (slices).end()) {                                                                 \
      MS_LOG(INFO) << "No output data slice, no need to infer input for node: " << (node)->fullname_with_scope(); \
      return false;                                                                                               \
    }                                                                                                             \
  } while (0)

using InferSliceFunc = bool (*)(const CNodePtr &, const SliceTensorMap &, SliceTensorMap *);

using PrimInferSliceFuncMap = HashMap<PrimitivePtr, InferSliceFunc, PrimitiveHasher, PrimitiveEqual>;

PrimInferSliceFuncMap &GetPrimInferSliceFuncMap();

InferSliceFunc GetInferSliceFunc(const CNodePtr &node);
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_INFER_FUNC_MAP_H_
