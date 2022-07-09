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
void NodeSliceInfo::Init(const std::vector<size_t> input_idxs, const std::vector<size_t> output_idxs,
                         const CNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  node_ = node;

  input_tensor_slices_.clear();
  for (auto input_idx : input_idxs) {
    auto shape = AnfAlgo::GetInputDeviceShape(node, input_idx);
    input_tensor_slices_.push_back(std::make_shared<TensorSliceInfo>(input_idx, shape));
  }
  output_tensor_slices_.clear();
  for (auto output_idx : output_idxs) {
    auto shape = AnfAlgo::GetOutputDeviceShape(node, output_idx);
    output_tensor_slices_.push_back(std::make_shared<TensorSliceInfo>(output_idx, shape));
  }
}

void NodeSliceInfo::Init(const CNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  node_ = node;

  auto input_num = common::AnfAlgo::GetInputTensorNum(node);
  input_tensor_slices_.clear();
  for (size_t i = 0; i < input_num; ++i) {
    auto shape = AnfAlgo::GetInputDeviceShape(node, i);
    input_tensor_slices_.push_back(std::make_shared<TensorSliceInfo>(i, shape));
  }
  auto output_num = common::AnfAlgo::GetOutputTensorNum(node);
  output_tensor_slices_.clear();
  for (size_t i = 0; i < output_num; ++i) {
    auto shape = AnfAlgo::GetOutputDeviceShape(node, i);
    output_tensor_slices_.push_back(std::make_shared<TensorSliceInfo>(i, shape));
  }
}

void NodeSliceInfo::InitStub(const CNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  node_ = node;

  auto input_num = common::AnfAlgo::GetInputTensorNum(node);
  input_tensor_slices_.clear();
  for (size_t i = 0; i < input_num; ++i) {
    auto shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, i);
    input_tensor_slices_.push_back(std::make_shared<TensorSliceInfo>(i, shape));
  }
  auto output_num = common::AnfAlgo::GetOutputTensorNum(node);
  output_tensor_slices_.clear();
  for (size_t i = 0; i < output_num; ++i) {
    auto shape = common::AnfAlgo::GetOutputInferShape(node, i);
    output_tensor_slices_.push_back(std::make_shared<TensorSliceInfo>(i, shape));
  }
}

void NodeSliceInfo::UpdateInputTensorSlices(size_t cut_value, std::vector<ShapeSliceInfo> *shape_slices) {
  for (auto &tensor_slice : input_tensor_slices_) {
    bool updated = false;
    for (auto &shape_slice : *shape_slices) {
      if (tensor_slice->GetTensorIdx() != shape_slice.tensor_idx) {
        continue;
      }
      for (auto &input_range : shape_slice.shape_range) {
        if (!tensor_slice->UpdateShapeRangeAndOthers(input_range.second.size(), input_range.first, shape_slice.is_depth,
                                                     &input_range.second)) {
          MS_LOG(EXCEPTION) << "Node [" << node_->fullname_with_scope() << "] update " << shape_slice.tensor_idx
                            << "th input tensor slice shape with axis " << input_range.first << " failed!";
        }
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

bool NodeSliceInfo::UpdateEveryAxis(const TensorSliceInfoPtr &tensor_slice, ShapeSliceInfo *shape_slice,
                                    size_t *cut_value) {
  MS_EXCEPTION_IF_NULL(tensor_slice);
  // one cut method may cut multi axis
  for (auto &dim_range : shape_slice->shape_range) {
    auto shape = AnfAlgo::GetOutputDeviceShape(node_, tensor_slice->GetTensorIdx());
    size_t dim_value = shape.at(dim_range.first);
    if (dim_value == 0) {
      MS_LOG(ERROR) << "Dim" << dim_range.first << " has value 0.";
      return false;
    }
    // calc cut num
    size_t new_cut = 1;
    if (dim_value >= *cut_value) {
      new_cut = *cut_value;
    } else {
      new_cut = dim_value;
      // tbd
      *cut_value = *cut_value / dim_value;
    }
    if (!dim_range.second.empty()) {
      // if have range data passed by peer input, then use the range data to update output
      if (!tensor_slice->UpdateShapeRangeAndOthers(new_cut, dim_range.first, shape_slice->is_depth,
                                                   &dim_range.second)) {
        MS_LOG(ERROR) << "Node [" << node_->fullname_with_scope() << "] update " << shape_slice->tensor_idx
                      << "th output tensor slice shape with axis " << dim_range.first << " failed!";
        return false;
      }
    } else {
      if (!tensor_slice->CutShapeAndRangeWithOneNode(*cut_value, dim_range.first)) {
        MS_LOG(ERROR) << "Node [" << node_->fullname_with_scope() << "] cut " << shape_slice->tensor_idx
                      << "th output tensor slice shape with axis " << dim_range.first << " failed!";
        return false;
      }
    }
  }
  return true;
}

void NodeSliceInfo::UpdateOutputTensorSlices(size_t cut_value, std::vector<ShapeSliceInfo> *shape_slices) {
  for (auto &tensor_slice : output_tensor_slices_) {
    bool updated = false;
    for (auto &shape_slice : *shape_slices) {
      if (tensor_slice->GetTensorIdx() != shape_slice.tensor_idx) {
        continue;
      }
      if (shape_slice.shape_range.empty()) {
        continue;
      }
      if (!UpdateEveryAxis(tensor_slice, &shape_slice, &cut_value)) {
        MS_LOG(EXCEPTION) << "Node [" << node_->fullname_with_scope() << "] Update output tensor slice shape failed!";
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

std::vector<int64_t> NodeSliceInfo::GetInputShape(size_t input_idx, size_t slice_idx) {
  const auto &tensor_slice = GetInputTensorSlice(input_idx);
  return tensor_slice->GetShapeBySliceIdx(slice_idx);
}

std::vector<int64_t> NodeSliceInfo::GetOutputShape(size_t output_idx, size_t slice_idx) {
  const auto &tensor_slice = GetOutputTensorSlice(output_idx);
  return tensor_slice->GetShapeBySliceIdx(slice_idx);
}

std::vector<int64_t> NodeSliceInfo::GetInputShapeRangeStart(size_t input_idx, size_t slice_idx) {
  const auto &tensor_slice = GetInputTensorSlice(input_idx);
  return tensor_slice->GetShapeRangeStartBySliceIdx(slice_idx);
}

std::vector<int64_t> NodeSliceInfo::GetOutputShapeRangeStart(size_t output_idx, size_t slice_idx) {
  const auto &tensor_slice = GetOutputTensorSlice(output_idx);
  return tensor_slice->GetShapeRangeStartBySliceIdx(slice_idx);
}

std::vector<int64_t> NodeSliceInfo::GetInputCutList(size_t input_idx) {
  const auto &tensor_slice = GetInputTensorSlice(input_idx);
  return tensor_slice->GetCutList();
}

std::vector<int64_t> NodeSliceInfo::GetOutputCutList(size_t output_idx) {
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
