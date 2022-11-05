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

#include <vector>
#include <map>
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/infer_data_slice/infer_func_map.h"
#include "ir/anf.h"

namespace mindspore {
namespace opt {
bool ElewiseOneInOneOutInferSliceFunc(const CNodePtr &node, const SliceTensorMap &output_slices,
                                      SliceTensorMap *input_slices) {
  MS_EXCEPTION_IF_NULL(node);
  *input_slices = output_slices;
  return true;
}

bool ElewiseOneInTwoOutInferSliceFunc(const CNodePtr &node, const SliceTensorMap &output_slices,
                                      SliceTensorMap *input_slices) {
  MS_EXCEPTION_IF_NULL(node);
  MS_FFTS_SLICE_INDEX_CHECK(output_slices, 0, node);
  (*input_slices)[0] = output_slices.at(0);
  return true;
}
}  // namespace opt
}  // namespace mindspore
