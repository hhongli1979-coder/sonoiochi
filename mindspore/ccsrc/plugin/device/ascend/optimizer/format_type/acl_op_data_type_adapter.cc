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

#include "plugin/device/ascend/optimizer/format_type/acl_op_data_type_adapter.h"

#include "include/common/utils/utils.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
namespace {
mindspore::HashSet<std::string> high_precision_op = {kConv2DOpName, kMatMulOpName, kBatchMatMulOpName,
                                                     kConv2DBackpropInputOpName, kConv2DBackpropFilterOpName};
}
bool AclOpDataTypeAdapter::Run(const mindspore::FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  std::vector<AnfNodePtr> nodes = TopoSort(func_graph->get_return());
  for (const auto &node : nodes) {
    MS_EXCEPTION_IF_NULL(node);
    auto input_dtypes = AnfAlgo::GetAllInputDeviceTypes(node);
    auto output_dtypes = AnfAlgo::GetAllOutputDeviceTypes(node);
    auto has_fp32 = std::any_of(output_dtypes.begin(), output_dtypes.end(),
                                [](TypeId type) { return type == TypeId::kNumberTypeFloat32; });
    if (has_fp32) {
      std::vector<TypeId> new_input_types;
      for (auto type : input_dtypes) {
        if (type == TypeId::kNumberTypeFloat16) {
          new_input_types.push_back(TypeId::kNumberTypeFloat32);
        } else {
          new_input_types.push_back(type);
        }
      }
      auto new_builder =
        std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>(AnfAlgo::GetSelectKernelBuildInfo(node));
      new_builder->SetInputsDeviceType(new_input_types);
      AnfAlgo::SetSelectKernelBuildInfo(new_builder->Build(), node.get());
      MS_LOG(INFO) << "Update data type for " << node->fullname_with_scope() << " from " << input_dtypes << " to "
                   << new_input_types;
    }
  }
  return true;
}
}  // namespace opt
}  // namespace mindspore