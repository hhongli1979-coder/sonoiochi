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

#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/data_axis_slice_factory.h"
#include <map>

namespace mindspore {
namespace opt {
InferAxisSliceFunc DataAxisSliceFactory::GetInferAxisFunc(const ::ge::AxisType &axis_type) {
  const std::map<::ge::AxisType, InferAxisSliceFunc> axis_slice_func_map = {
    {::ge::AxisType::UNSPLIT, DefaultInferFunc}, {::ge::AxisType::ELEMENTWISE, ElementwiseInferFunc}};
  if (axis_slice_func_map.find(axis_type) == axis_slice_func_map.end()) {
    return nullptr;
  }
  return axis_slice_func_map.at(axis_type);
}

uint32_t DataAxisSliceFactory::DefaultInferFunc(const CNodePtr &node, const ::ge::AxisTypeInfo &axis_type_info,
                                                const SliceTensorVec &output_slice_vec,
                                                SliceTensorVec *input_slice_vec) {
  MS_EXCEPTION_IF_NULL(input_slice_vec);
  *input_slice_vec = output_slice_vec;
  return 0;
}

uint32_t DataAxisSliceFactory::ElementwiseInferFunc(const CNodePtr &node, const ::ge::AxisTypeInfo &axis_type_info,
                                                    const SliceTensorVec &output_slice_vec,
                                                    SliceTensorVec *input_slice_vec) {
  MS_EXCEPTION_IF_NULL(input_slice_vec);
  *input_slice_vec = output_slice_vec;
  return 0;
}
}  // namespace opt
}  // namespace mindspore
