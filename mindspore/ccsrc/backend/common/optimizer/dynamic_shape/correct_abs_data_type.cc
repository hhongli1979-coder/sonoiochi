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

#include "backend/common/optimizer/dynamic_shape/correct_abs_data_type.h"

#include <memory>
#include <string>
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/optimizer/helper.h"
#include "utils/anf_utils.h"

namespace mindspore {
namespace opt::dynamic_shape {
namespace {
bool CorrectIfMismatch(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  auto out_num = common::AnfAlgo::GetOutputTensorNum(node);
  auto node_abs = node->abstract();
  MS_EXCEPTION_IF_NULL(node_abs);
  if (node_abs->isa<abstract::AbstractTensor>()) {
    if (out_num != 1) {
      MS_LOG(EXCEPTION) << "Output of " << node->fullname_with_scope()
                        << " is a Tensor, its output num must be one, but got " << out_num;
    }
    auto infer_type = common::AnfAlgo::GetOutputInferDataType(node, 0);
    auto device_type = AnfAlgo::GetOutputDeviceDataType(node, 0);
    if (infer_type != device_type) {
      auto shape_ptr = node_abs->BuildShape();
      auto new_abstract = std::make_shared<abstract::AbstractTensor>(TypeIdToType(device_type), shape_ptr);
      node->set_abstract(new_abstract);
    }
    return true;
  } else if (node_abs->isa<abstract::AbstractTuple>()) {
    auto abstract_tuple = node_abs->cast<abstract::AbstractTuplePtr>();
    MS_EXCEPTION_IF_NULL(abstract_tuple);
    AbstractBasePtrList abstract_list;
    for (size_t output_index = 0; output_index < out_num; ++output_index) {
      auto cur_element = abstract_tuple->elements()[output_index];
      MS_EXCEPTION_IF_NULL(cur_element);
      auto infer_type = common::AnfAlgo::GetOutputInferDataType(node, output_index);
      auto device_type = AnfAlgo::GetOutputDeviceDataType(node, output_index);
      if (infer_type != device_type) {
        auto shape_ptr = cur_element->BuildShape();
        auto new_abstract = std::make_shared<abstract::AbstractTensor>(TypeIdToType(device_type), shape_ptr);
        abstract_list.push_back(new_abstract);
      } else {
        abstract_list.push_back(cur_element);
      }
    }
    auto new_abstract_tuples = std::make_shared<abstract::AbstractTuple>(abstract_list);
    node->set_abstract(new_abstract_tuples);
    return true;
  }

  MS_LOG(WARNING) << "Output of " << node->fullname_with_scope() << " is neither a Tensor nor a Tuple of Tensor, but "
                  << node_abs->ToString();
  return false;
}
}  // namespace

bool CorrectAbstractDataType::Run(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  bool changed = false;
  auto nodes = TopoSort(func_graph->get_return());
  for (const auto &node : nodes) {
    CNodePtr cnode = node->cast<CNodePtr>();
    if (cnode == nullptr || !AnfUtils::IsRealKernel(cnode)) {
      continue;
    }

    changed = CorrectIfMismatch(cnode) || changed;
  }

  return changed;
}
}  // namespace opt::dynamic_shape
}  // namespace mindspore
