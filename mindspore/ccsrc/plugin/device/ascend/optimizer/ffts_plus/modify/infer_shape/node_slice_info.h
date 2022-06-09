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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_NODE_SLICE_INFO_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_NODE_SLICE_INFO_H_
#include <vector>
#include <map>
#include <string>
#include <memory>
#include <utility>
#include "base/base.h"
#include "ir/anf.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/op_cut/op_cut.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/tensor_slice_info.h"

namespace mindspore {
namespace opt {
// cutplan_idx, {tensor_idx : cut_idx, axis, range}
using DataSlice = std::vector<std::map<size_t, std::vector<std::vector<std::vector<size_t>>>>>;

struct ShapeSliceInfo {
  // input or output index
  size_t tensor_idx;
  // if is depth
  bool is_depth = true;
  // key: axis, value: shape range for the dim
  std::map<size_t, std::vector<DimRange>> shape_range;
};

class NodeSliceInfo {
 public:
  NodeSliceInfo() = default;
  ~NodeSliceInfo() = default;

  void Init(const CNodePtr &node);
  void Init(const std::vector<size_t> input_idxs, const std::vector<size_t> output_idxs, const CNodePtr &node);
  void UpdateInputTensorSlices(size_t cut_value, std::vector<ShapeSliceInfo> *shape_slices);
  void UpdateOutputTensorSlices(size_t cut_value, std::vector<ShapeSliceInfo> *shape_slices);

  uint32_t scope_id() { return scope_id_; }
  void set_scope_id(uint32_t scope_id) { scope_id_ = scope_id; }
  size_t slice_num() { return slice_num_; }
  TensorSliceInfoPtr GetInputTensorSlice(size_t input_idx);
  TensorSliceInfoPtr GetOutputTensorSlice(size_t output_idx);
  std::vector<size_t> GetInputShape(size_t input_idx, size_t slice_idx);
  std::vector<size_t> GetOutputShape(size_t output_idx, size_t slice_idx);
  std::vector<size_t> GetInputShapeRangeStart(size_t input_idx, size_t slice_idx);
  std::vector<size_t> GetOutputShapeRangeStart(size_t output_idx, size_t slice_idx);
  std::vector<size_t> GetInputCutList(size_t input_idx);
  std::vector<size_t> GetOutputCutList(size_t output_idx);
  void set_data_slice_vec(const DataSlice &data_slice_vec) { data_slice_vec_ = data_slice_vec; }
  const DataSlice &data_slice_vec() { return data_slice_vec_; }
  void set_tensor_reduce_infos(const std::vector<TensorReduceInfo> &tensor_reduce_infos) {
    tensor_reduce_infos_ = tensor_reduce_infos;
  }
  const std::vector<TensorReduceInfo> &tensor_reduce_infos() { return tensor_reduce_infos_; }

  void SetSliceNodes(const std::vector<AnfNodePtr> &slice_nodes);
  std::vector<AnfNodePtr> GetSliceNodesByOutputIdx(size_t output_idx);
  std::vector<AnfNodePtr> get_slice_nodes() { return slice_nodes_; }
  void SetPhonyConcat(const AnfNodePtr &phony_concat, size_t output_idx);
  AnfNodePtr GetPhonyConcatByOutputIdx(size_t output_idx);

 private:
  bool UpdateEveryAxis(const TensorSliceInfoPtr &tensor_slice, ShapeSliceInfo *shape_slice, size_t *cut_value);

  CNodePtr node_;
  // thread scope id
  uint32_t scope_id_ = 0;
  // total slice num for node
  size_t slice_num_ = 1;
  // slice info for input tensors
  std::vector<TensorSliceInfoPtr> input_tensor_slices_;
  // slice info for output tensors
  std::vector<TensorSliceInfoPtr> output_tensor_slices_;
  // reduce info for output tensors
  std::vector<TensorReduceInfo> tensor_reduce_infos_;
  // used to update attr in SliceNodes
  DataSlice data_slice_vec_;
  // sliced nodes, size of slice_num
  std::vector<AnfNodePtr> slice_nodes_;
  // get item list for output, size of output num
  std::vector<std::vector<AnfNodePtr>> get_item_lists_;
  // phony concat for the output, key: output_idx, value: phony_concat node
  std::map<size_t, AnfNodePtr> phony_concats_;
};

using NodeSliceInfoPtr = std::shared_ptr<NodeSliceInfo>;
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_NODE_SLICE_INFO_H_
