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

#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/node_slice_info.h"
#include "utils/anf_utils.h"
#include "base/base.h"
#include "ir/anf.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "backend/common/optimizer/helper.h"

namespace mindspore {
namespace opt {
NodeSliceInfo::NodeSliceInfo(const CNodePtr &node) { Init(node); }

void NodeSliceInfo::Init(const CNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  node_ = node;

  auto input_num = common::AnfAlgo::GetInputTensorNum(node);
  for (size_t i = 0; i < input_num; ++i) {
    auto shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, i);
    input_tensor_slices_.push_back(std::make_shared<TensorSliceInfo>(i, shape));
  }
  auto output_num = common::AnfAlgo::GetOutputTensorNum(node);
  for (size_t i = 0; i < output_num; ++i) {
    auto shape = common::AnfAlgo::GetOutputInferShape(node, i);
    output_tensor_slices_.push_back(std::make_shared<TensorSliceInfo>(i, shape));
  }
}

void NodeSliceInfo::UpdateInputTensorSlices(const std::vector<ShapeSliceInfo> &shape_slices, size_t cut_value) {
  for (auto &tensor_slice : input_tensor_slices_) {
    bool updated = false;
    for (auto &shape_slice : shape_slices) {
      if (tensor_slice->GetTensorIdx() != shape_slice.idx) {
        continue;
      }
      for (auto &input_range : shape_slice.shape_range) {
        tensor_slice->UpdateSliceShapeInfo(input_range.second.size(), input_range.first, input_range.second);
      }
      updated = true;
      break;
    }
    if (!updated) {
      // tensor not sliced, just copy
      tensor_slice->CopyShapeAndRangeStart(cut_value);
    }
  }
}

void NodeSliceInfo::UpdateOutputTensorSlices(const std::vector<ShapeSliceInfo> &shape_slices, size_t cut_value) {
  for (auto &tensor_slice : output_tensor_slices_) {
    bool updated = false;
    for (auto &shape_slice : shape_slices) {
      if (tensor_slice->GetTensorIdx() != shape_slice.idx) {
        continue;
      }
      for (auto &output_range : shape_slice.shape_range) {
        tensor_slice->UpdateSliceShapeInfo(output_range.second.size(), output_range.first, output_range.second);
      }
      updated = true;
      break;
    }
    if (!updated) {
      // tensor not sliced, just copy
      tensor_slice->CopyShapeAndRangeStart(cut_value);
    }
  }
  // update slice num
  slice_num_ *= cut_value;
}

TensorSliceInfoPtr NodeSliceInfo::GetInputTensorSlice(size_t input_idx) {
  for (auto &tensor_slice : input_tensor_slices_) {
    if (tensor_slice->GetTensorIdx() == input_idx) {
      return tensor_slice;
    }
  }
  MS_LOG(EXCEPTION) << "Can not find input tensor slice with index[" << input_idx
                    << "] for node: " << node_->DebugString();
}

TensorSliceInfoPtr NodeSliceInfo::GetOutputTensorSlice(size_t output_idx) {
  for (auto &tensor_slice : output_tensor_slices_) {
    if (tensor_slice->GetTensorIdx() == output_idx) {
      return tensor_slice;
    }
  }
  MS_LOG(EXCEPTION) << "Can not find output tensor slice with index[" << output_idx
                    << "] for node: " << node_->DebugString();
}

std::vector<size_t> NodeSliceInfo::GetInputShape(size_t input_idx, size_t slice_idx) {
  const auto &tensor_slice = GetInputTensorSlice(input_idx);
  return tensor_slice->GetShapeBySliceIdx(slice_idx);
}

std::vector<size_t> NodeSliceInfo::GetOutputShape(size_t output_idx, size_t slice_idx) {
  const auto &tensor_slice = GetOutputTensorSlice(output_idx);
  return tensor_slice->GetShapeBySliceIdx(slice_idx);
}

std::vector<size_t> NodeSliceInfo::GetInputShapeRangeStart(size_t input_idx, size_t slice_idx) {
  const auto &tensor_slice = GetInputTensorSlice(input_idx);
  return tensor_slice->GetShapeRangeStartBySliceIdx(slice_idx);
}

std::vector<size_t> NodeSliceInfo::GetOutputShapeRangeStart(size_t output_idx, size_t slice_idx) {
  const auto &tensor_slice = GetOutputTensorSlice(output_idx);
  return tensor_slice->GetShapeRangeStartBySliceIdx(slice_idx);
}

std::vector<size_t> NodeSliceInfo::GetInputCutList(size_t input_idx) {
  const auto &tensor_slice = GetInputTensorSlice(input_idx);
  return tensor_slice->GetCutList();
}

std::vector<size_t> NodeSliceInfo::GetOutputCutList(size_t output_idx) {
  const auto &tensor_slice = GetOutputTensorSlice(output_idx);
  return tensor_slice->GetCutList();
}

void NodeSliceInfo::SetSliceNodes(const std::vector<AnfNodePtr> &slice_nodes) {
  slice_nodes_ = slice_nodes;
  auto output_num = common::AnfAlgo::GetOutputTensorNum(node_);
  if (output_num > 1) {
    // multi output, create get_item
    get_item_lists_ = std::vector<std::vector<AnfNodePtr>>(output_num, std::vector<AnfNodePtr>{});
    auto graph = node_->func_graph();
    for (size_t slice_idx = 0; slice_idx < slice_num_; ++slice_idx) {
      std::vector<AnfNodePtr> get_items;
      CreateMultipleOutputsOfAnfNode(graph, node_, output_num, &get_items);
      for (size_t output_idx = 0; output_idx < output_num; ++output_idx) {
        get_item_lists_[output_idx].push_back(get_items[output_idx]);
      }
    }
  }
}

std::vector<AnfNodePtr> NodeSliceInfo::GetSliceNodesByOutputIdx(size_t output_idx) {
  bool is_single_output = get_item_lists_.empty();
  size_t output_num = is_single_output ? 1 : get_item_lists_.size();
  if (output_idx >= output_num) {
    MS_LOG(EXCEPTION) << "Node[" << node_->DebugString() << "] only has " << output_num
                      << " outputs, but got output index: " << output_idx;
  }
  return is_single_output ? slice_nodes_ : get_item_lists_[output_idx];
}

void NodeSliceInfo::SetPhonyConcat(const AnfNodePtr &phony_concat, size_t output_idx) {
  phony_concats_[output_idx] = phony_concat;
}

AnfNodePtr NodeSliceInfo::GetPhonyConcatByOutputIdx(size_t output_idx) {
  return phony_concats_.count(output_idx) == 0 ? nullptr : phony_concats_[output_idx];
}
}  // namespace opt
}  // namespace mindspore