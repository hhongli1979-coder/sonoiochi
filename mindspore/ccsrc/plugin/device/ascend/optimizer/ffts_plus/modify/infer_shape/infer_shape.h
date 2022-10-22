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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_INFER_SHAPE_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_INFER_SHAPE_H_

#include <vector>
#include <map>
#include <utility>
#include "ir/anf.h"
#include "utils/hash_map.h"
#include "backend/common/session/kernel_graph.h"
#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/ffts_knowledge_lib.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/cut_utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/cut_plan/ffts_cut_plan.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/node_slice_info.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/infer_data_slice/infer_func_map.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/data_axis_slice_factory.h"

namespace mindspore {
namespace opt {
class InferNodeShape {
 public:
  InferNodeShape(const CNodePtr &node, const NodeCutPlanInfoPtr &node_cut_plan_info);
  ~InferNodeShape() = default;
  NodeSliceInfoPtr Process();

 private:
  void MergeAllCutPlans();
  bool FillOutputShapeRange(size_t cut_plan_idx, std::vector<ShapeSliceInfo> *output_shape_slices);
  bool GetReduceInputTensorShape(const CutPlan &cut_plan, size_t cut, std::vector<ShapeSliceInfo> *input_shape_slices);
  bool GetOutputCutSlice(const std::vector<ShapeSliceInfo> &output_shape_slices, size_t cut, size_t cut_idx,
                         SliceTensorMap *output_cut_slice) const;
  bool CallInferDataSliceFromCANN(const SliceTensorMap &output_slices, SliceTensorMap *input_slices) const;
  bool CallInferDataSlice(const SliceTensorMap &output_slices, SliceTensorMap *input_slices) const;
  bool UpdateInputShapeSlice(const SliceTensorMap &input_cut_slice, const CutPlan &cut_plan,
                             std::vector<ShapeSliceInfo> *input_shape_slices) const;
  bool SetInputSlice(const ::ge::AxisTypeInfo &axis_type_info, const SliceTensorVec &input_slice_vec,
                     SliceTensorMap *input_slices) const;
  bool InferAxisSlice(const SliceTensorMap &output_slices, const ::ge::AxisTypeInfo &axis_type_info,
                      SliceTensorMap *input_slices) const;
  bool CallOpInferShape(const std::vector<ShapeSliceInfo> &output_shape_slices, const CutPlan &cut_plan, size_t cut,
                        std::vector<ShapeSliceInfo> *input_shape_slices) const;
  bool InferInputTensorShape(size_t cut_plan_idx, std::vector<ShapeSliceInfo> *output_shape_slices);
  bool InferSingleNode();

  CNodePtr node_;
  NodeCutPlanInfoPtr node_cut_plan_info_;
  NodeSliceInfoPtr node_slice_info_;
  std::vector<TensorReduceInfo> tensor_reduce_infos_;
};

class InferShape {
 public:
  InferShape() = default;
  ~InferShape() = default;

  bool InferShapeForFFTS(const KernelGraphPtr &graph, const std::vector<CNodePtr> &nodes,
                         const FFTSKnowledgeLibPtr &knowledge_lib, const FFTSCutPlanInfo &node_cut_plan_info_map,
                         HashMap<AnfNodePtr, NodeSliceInfoPtr> *node_slice_info_map);
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_INFER_SHAPE_H_
