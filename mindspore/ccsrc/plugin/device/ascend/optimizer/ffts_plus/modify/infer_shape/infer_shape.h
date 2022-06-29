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
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/node_slice_info.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/infer_data_slice/infer_func_map.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/cut_utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/cut_plan/ffts_cut_plan.h"

namespace mindspore {
namespace opt {
class InferNodeShape {
 public:
  // TODO(ycj): del
  InferNodeShape() {}
  InferNodeShape(const CNodePtr &node, const NodeCutPlanInfoPtr &node_cut_plan_info);
  ~InferNodeShape() = default;
  NodeSliceInfoPtr Process();

  std::vector<ShapeSliceInfo> InferNodeInputShapeStub(const CNodePtr &node, size_t axis, size_t cut_value);

  std::vector<ShapeSliceInfo> InferNodeOutputShapeStub(const CNodePtr &node, size_t axis, size_t cut_value);

 private:
  void MergeAllCutPlans();
  void FillOutputShapeRange(size_t cut_plan_idx, std::vector<ShapeSliceInfo> *output_shape_slices);
  bool GetReduceInputTensorShape(const CutPlan &cut_plan, size_t cut, std::vector<ShapeSliceInfo> *input_shape_slices);
  bool GetNodeOutputCutSlices(const std::vector<ShapeSliceInfo> &output_shape_slices, size_t cut, size_t cut_idx,
                              std::map<size_t, std::vector<std::vector<std::vector<size_t>>>> *node_output_slices);
  bool GetOutputCutSlice(const std::vector<ShapeSliceInfo> &output_shape_slices, size_t cut, size_t cut_idx,
                         std::map<size_t, std::vector<std::vector<size_t>>> *output_cut_slice);
  bool CallInferDataSlice(const SliceTensorMap &output_slices, SliceTensorMap *input_slices);
  bool UpdateInputShapeSlice(const SliceTensorMap &input_cut_slice, const CutPlan &cut_plan,
                             std::vector<ShapeSliceInfo> *input_shape_slices);
  bool CallOpInferShape(const std::vector<ShapeSliceInfo> &output_shape_slices, const CutPlan &cut_plan, size_t cut,
                        std::vector<ShapeSliceInfo> *input_shape_slices);
  void InferInputTensorShape(size_t cut_plan_idx, const std::vector<ShapeSliceInfo> &output_shape_slices);
  void InferSingleNode();

  void GetShapeSlice(const std::vector<size_t> &shape, size_t axis, size_t cut_value, ShapeSliceInfo *shape_slice);

  CNodePtr node_;
  NodeCutPlanInfoPtr node_cut_plan_info_;
  NodeSliceInfoPtr node_slice_info_;
  std::vector<TensorReduceInfo> tensor_reduce_infos_;
  // set to NodeSliceInfo's data_slice_vec_
  // TODO(ycj): check if needed by MS
  DataSlice data_slice_vec_;
};

class InferShape {
 public:
  InferShape() = default;
  ~InferShape() = default;

  bool InferShapeForFFTS(const KernelGraphPtr &graph, const std::vector<CNodePtr> &nodes,
                         const FFTSKnowledgeLibPtr &knowledge_lib, const FFTSCutPlanInfo &node_cut_plan_info_map,
                         HashMap<AnfNodePtr, NodeSliceInfoPtr> *node_slice_info_map);

  void InferShapeForFFTSStub(const KernelGraphPtr &graph, const FFTSKnowledgeLibPtr &knowledge_lib,
                             HashMap<AnfNodePtr, NodeSliceInfoPtr> *node_slice_info_map);
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_INFER_SHAPE_H_
