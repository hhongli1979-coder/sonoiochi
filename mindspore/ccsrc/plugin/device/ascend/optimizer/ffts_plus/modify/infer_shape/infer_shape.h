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
#include "plugin/device/ascend/optimizer/ffts_plus/modify/op_cut/op_cut.h"

namespace mindspore {
namespace opt {
class UsedCutPlan {
 public:
  UsedCutPlan() = default;
  ~UsedCutPlan() = default;

  void AddCutPlanAndCut(const CutPlan &cut_plan, size_t cut);
  // get total cut num of all used cut plans
  size_t GetNewCutNum() const;
  size_t GetCutPlanNum() const;
  CutPlan GetCutPlan(size_t cut_plan_idx) const;
  size_t GetCutNum(size_t cut_plan_idx) const;
  int32_t GetCutId(size_t cut_plan_idx) const;

  std::vector<int32_t> GetAllInputTensorIdx() const;
  std::vector<int32_t> GetAllOutputTensorIdx() const;

  // TODO(tbd)
  // get {tensor idx : axes} with cut plan idx
  std::map<int64_t, std::vector<int64_t>> GetOutputTensorIdxAndAxis(size_t cut_plan_idx) const;
  std::vector<int32_t> GetInTensorIdx(size_t cut_plan_idx) const;
  std::vector<int32_t> GetOutTensorIdx(size_t cut_plan_idx) const;
  std::vector<int64_t> GetInTensorAxis(size_t cut_plan_idx, int32_t tensor_idx) const;
  std::vector<int64_t> GetOutTensorAxis(size_t cut_plan_idx, int32_t tensor_idx) const;

 private:
  std::vector<size_t> cuts_;
  std::vector<CutPlan> cut_plans_;
};

class InferNodeShape {
 public:
  // TODO(ycj): del
  InferNodeShape() {}
  InferNodeShape(const CNodePtr &node, const NodeCalcInfoPtr &node_calc_info);
  ~InferNodeShape() = default;
  // set used cut plan and get new cut
  void ConstructNodeCutInfo(size_t cut, size_t *new_cut);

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
  NodeCalcInfoPtr node_calc_info_;
  UsedCutPlan used_cut_plan_;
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
                         const std::vector<size_t> &cuts,
                         const HashMap<AnfNodePtr, NodeCalcInfoPtr> &node_calc_info_map,
                         HashMap<AnfNodePtr, NodeSliceInfoPtr> *node_slice_info_map);

  void InferShapeForFFTSStub(const KernelGraphPtr &graph, const FFTSKnowledgeLibPtr &knowledge_lib,
                             HashMap<AnfNodePtr, NodeSliceInfoPtr> *node_slice_info_map);
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_INFER_SHAPE_H_
