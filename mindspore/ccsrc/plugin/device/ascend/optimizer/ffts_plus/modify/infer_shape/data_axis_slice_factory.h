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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_DATA_AXIS_SLICE_FACTORY_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_DATA_AXIS_SLICE_FACTORY_H_

#include <vector>
#include <utility>
#include "plugin/device/ascend/optimizer/ffts_plus/common/cut_utils.h"
#include "graph/axis_type_info.h"

namespace mindspore {
namespace opt {
// cut tensor : axis : dim_range
using SliceTensorVec = std::vector<std::vector<std::vector<int64_t>>>;
using InferAxisSliceFunc =
  std::function<uint32_t(const CNodePtr &node, const ::ge::AxisTypeInfo &axis_type_info,
                         const SliceTensorVec &output_slice_vec, SliceTensorVec *input_slice_vec)>;

class DataAxisSliceFactory {
 public:
  static DataAxisSliceFactory GetInstance() {
    static DataAxisSliceFactory factory;
    return factory;
  }
  InferAxisSliceFunc GetInferAxisFunc(const ::ge::AxisType &axis_type);

 private:
  static uint32_t DefaultInferFunc(const CNodePtr &node, const ::ge::AxisTypeInfo &axis_type_info,
                                   const SliceTensorVec &output_slice_vec, SliceTensorVec *input_slice_vec);
  static uint32_t ElementwiseInferFunc(const CNodePtr &node, const ::ge::AxisTypeInfo &axis_type_info,
                                       const SliceTensorVec &output_slice_vec, SliceTensorVec *input_slice_vec);
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_DATA_AXIS_SLICE_FACTORY_H_
