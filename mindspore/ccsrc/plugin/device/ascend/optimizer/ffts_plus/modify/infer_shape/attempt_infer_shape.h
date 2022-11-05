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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_ATTEMPT_INFER_SHAPE_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_ATTEMPT_INFER_SHAPE_H_

#include <vector>
#include <map>
#include <utility>
#include "ir/anf.h"
#include "utils/hash_map.h"
#include "backend/common/session/kernel_graph.h"
#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/ffts_knowledge_lib.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/node_slice_info.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/infer_data_slice/infer_func_map.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/cut_utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/cut_plan/ffts_cut_plan.h"
#include "graph/operator_factory_impl.h"
#include "graph/utils/op_desc_utils.h"

namespace mindspore {
namespace opt {
struct ShapeRange {
  ShapeRange(int64_t in_lower, int64_t in_upper, int64_t out_lower, int64_t out_upper)
      : input_range_(in_lower, in_upper), output_range_(out_lower, out_upper) {}
  DimRange input_range_;
  DimRange output_range_;
};

class AttemptInferShape {
 public:
  explicit AttemptInferShape(const CNodePtr &node) : node_(node) {}
  ~AttemptInferShape() = default;
  bool UpdateShapeSliceInfoByForwardInfer(size_t cut, const CutPlan &cut_plan,
                                          std::vector<ShapeSliceInfo> *output_shape_slices,
                                          std::vector<ShapeSliceInfo> *input_shape_slices) const;

 private:
  bool FullFillInputSliceInfo(const CutPlan &cut_plan, std::vector<ShapeSliceInfo> *input_shape_slices) const;
  bool FullFillOutputSliceInfo(size_t cut, std::vector<ShapeSliceInfo> *output_shape_slices) const;
  bool CheckOneToOneMapping(const std::vector<ShapeSliceInfo> &input_shape_slices,
                            const std::vector<ShapeSliceInfo> &output_shape_slices) const;
  bool UpdateOutputShapeSliceInfo(size_t cut, const std::vector<ShapeSliceInfo> &output_shape_slices,
                                  std::map<size_t, std::vector<DimRange>> *output_dim_ranges) const;
  // functions for update input shape slice
  void CalcInputShapeRange(int64_t input_dim_value, int64_t output_dim_value, const ShapeRange &orig_shape_range,
                           ShapeRange *shape_range) const;
  bool UpdateInputShapeSliceInfo(size_t cut_idx, const std::map<size_t, std::map<size_t, int64_t>> &input_change,
                                 const std::vector<ShapeSliceInfo> &output_shape_slices,
                                 std::vector<ShapeSliceInfo> *input_shape_slices) const;
  // functions for binary match
  bool CalcOutputDimValueWithRange(const std::vector<ShapeSliceInfo> &output_shape_slices, size_t output_axis,
                                   size_t cut_idx, int64_t *out_dim_value) const;
  bool CalcInputDimValueWithOrigDimValue(int64_t input_orig_dim, int64_t output_orig_dim, int64_t out_dim_value,
                                         int64_t *in_dim_value) const;
  void FillDimValueMap(const std::vector<ShapeSliceInfo> &shape_slices, int64_t dim_value, size_t axis,
                       std::map<size_t, std::map<size_t, int64_t>> *dim_value_map) const;
  bool SetInputOriginShape(size_t input_idx, ::ge::GeTensorDesc *input_tensor) const;
  bool GetOutputDimShape(const ::ge::OpDescPtr &op_desc, ::ge::Operator *ge_op,
                         std::map<size_t, std::map<size_t, int64_t>> *output_target) const;
  bool GetOutputDimShapeFromInputByInferShape(const std::map<size_t, std::map<size_t, int64_t>> &input_change,
                                              std::map<size_t, std::map<size_t, int64_t>> *output_target) const;
  bool GetInputDimUpperBound(std::map<size_t, std::map<size_t, int64_t>> *input_change,
                             std::map<size_t, std::map<size_t, int64_t>> *output_target, int64_t *upper_bound) const;
  bool GetInputDimLowerBound(std::map<size_t, std::map<size_t, int64_t>> *input_change,
                             std::map<size_t, std::map<size_t, int64_t>> *output_target, int64_t *lower_bound) const;
  bool MatchInputDimValueBetweenBounds(int64_t lower_bound, int64_t upper_bound,
                                       std::map<size_t, std::map<size_t, int64_t>> *input_change,
                                       std::map<size_t, std::map<size_t, int64_t>> *output_target) const;
  bool SingleCutMatchInputAndOutput(size_t cut_idx, const CutPlan &cut_plan,
                                    const std::vector<ShapeSliceInfo> &output_shape_slices,
                                    std::vector<ShapeSliceInfo> *input_shape_slices) const;

  CNodePtr node_;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_ATTEMPT_INFER_SHAPE_H_
