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

#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/infer_shape.h"
#include <vector>
#include "utils/anf_utils.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
std::vector<ShapeSliceInfo> InferNodeShape::InferNodeInputShapeStub(const CNodePtr &node, size_t axis,
                                                                    size_t cut_value) {
  auto input_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, 0);
  ShapeSliceInfo input_shape_slice;
  GetShapeSlice(input_shape, axis, cut_value, &input_shape_slice);
  return std::vector<ShapeSliceInfo>{input_shape_slice};
}

std::vector<ShapeSliceInfo> InferNodeShape::InferNodeOutputShapeStub(const CNodePtr &node, size_t axis,
                                                                     size_t cut_value) {
  auto output_shape = common::AnfAlgo::GetOutputInferShape(node, 0);
  ShapeSliceInfo output_shape_slice;
  GetShapeSlice(output_shape, axis, cut_value, &output_shape_slice);
  return std::vector<ShapeSliceInfo>{output_shape_slice};
}

void InferNodeShape::GetShapeSlice(const std::vector<size_t> &shape, size_t axis, size_t cut_value,
                                   ShapeSliceInfo *shape_slice) {
  if (axis >= shape.size()) {
    MS_LOG(EXCEPTION) << "Index out of range, shape is " << shape.size() << "-D, but got index " << axis;
  }
  if (cut_value == 0 || shape[axis] < cut_value) {
    MS_LOG(EXCEPTION) << "Cut length error, shape dim is " << shape[axis] << ", but got cut length " << cut_value;
  }
  shape_slice->idx = 0;
  for (size_t i = 0; i < shape.size(); ++i) {
    shape_slice->shape_range[i] = std::vector<DimRange>{};
  }

  std::vector<DimRange> cut_range;
  size_t base_size = shape[axis] / cut_value;
  size_t len = shape[axis] % cut_value;
  size_t begin_index = 0;
  for (size_t dim = 0; dim < shape.size(); ++dim) {
    if (dim == axis) {
      for (size_t cut_idx = 0; cut_idx < cut_value; ++cut_idx) {
        size_t cut_size = cut_idx < len ? base_size + 1 : base_size;
        (void)shape_slice->shape_range[dim].emplace_back(begin_index, begin_index + cut_size);
        begin_index += cut_size;
      }
    } else {
      (void)shape_slice->shape_range[dim].emplace_back(0, shape[dim]);
    }
  }
}

// TODO 正式函数
void InferShape::InferShapeForFFTSStub(const KernelGraphPtr &graph, const FFTSKnowledgeLibPtr &knowledge_lib,
                                       HashMap<AnfNodePtr, NodeSliceInfoPtr> *node_slice_info_map) {
  auto nodes = TopoSort(graph->get_return());
  auto infer_node_shape = std::make_shared<InferNodeShape>();
  // slice all real cnode
  for (auto &node : nodes) {
    FFTSNodeInfo node_info;
    if (AnfUtils::IsRealCNodeKernel(node) && knowledge_lib->GetNodeInfo(node->fullname_with_scope(), &node_info)) {
      auto cnode = node->cast<CNodePtr>();
      auto node_slice_info = std::make_shared<NodeSliceInfo>(cnode);
      const auto &input_shape_slices =
        infer_node_shape->InferNodeInputShapeStub(cnode, node_info.cut_type[0], node_info.cut_value[0]);
      const auto &output_shape_slices =
        infer_node_shape->InferNodeOutputShapeStub(cnode, node_info.cut_type[0], node_info.cut_value[0]);
      node_slice_info->set_scope_id(node_info.scope_id);
      node_slice_info->UpdateInputTensorSlices(input_shape_slices, node_info.cut_value[0]);
      node_slice_info->UpdateOutputTensorSlices(output_shape_slices, node_info.cut_value[0]);
      node_slice_info_map->emplace(cnode, node_slice_info);
    }
  }
}

}  // namespace opt
}  // namespace mindspore
