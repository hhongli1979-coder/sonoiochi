/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/akg/akg_gpu_kernel_build.h"
#include <memory>
#include "kernel/common_utils.h"
#include "plugin/device/gpu/kernel/akg/akg_gpu_kernel_mod.h"
#include "kernel/akg/akg_kernel_json_generator.h"
#include "utils/ms_utils.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "common/graph_kernel/graph_kernel_flags.h"

namespace mindspore {
namespace kernel {
constexpr int32_t ARGS_SIZE = 1;
constexpr int kNumber3 = 3;

void AkgGpuKernelBuilder::AkgSetKernelMod(const KernelPackPtr &kernel_pack,
                                          const AkgKernelJsonGenerator &json_generator, const AnfNodePtr &anf_node) {
  const auto &flags = graphkernel::GraphKernelFlags::GetInstance();
  auto kernel_mod_ptr = flags.enable_debug_mode ? std::make_shared<AkgGpuKernelModDebug>(kernel_pack)
                                                : std::make_shared<AkgGpuKernelMod>(kernel_pack);
  auto kernel_json_info = kernel_pack->kernel_json_info();
  kernel_mod_ptr->SetInputSizeList(json_generator.input_size_list());
  kernel_mod_ptr->SetOutputSizeList(json_generator.output_size_list());
  kernel_mod_ptr->SetWorkspaceSizeList(kernel_json_info.workspaces);
  AnfAlgo::SetKernelMod(kernel_mod_ptr, anf_node.get());
}

kernel::JsonNodePair CollectNode(const AnfNodePtr &node, const std::vector<AnfNodePtr> &anf_nodes) {
  FuncGraphPtr sub_func_graph = common::AnfAlgo::GetCNodeFuncGraphPtr(node);
  MS_EXCEPTION_IF_NULL(sub_func_graph);
  auto mng = sub_func_graph->manager();
  if (mng == nullptr) {
    mng = Manage(sub_func_graph, true);
    sub_func_graph->set_manager(mng);
  }
  AnfNodePtrList input_list;
  AnfNodePtrList output_list;
  auto parameters = sub_func_graph->parameters();
  input_list.insert(input_list.cbegin(), parameters.begin(), parameters.end());
  GetFuncGraphOutputNodes(sub_func_graph, &output_list);
  mindspore::graphkernel::DumpOption option;
  option.get_target_info = true;
  AkgKernelJsonGenerator akg_kernel_json_generator(option);
  if (!akg_kernel_json_generator.CollectFusedJson(anf_nodes, input_list, output_list)) {
    MS_EXCEPTION(UnknownError) << "Collect op info file failed. op[" << node->fullname_with_scope() << "].";
  }
  return std::make_pair(akg_kernel_json_generator, node);
}

std::map<std::pair<std::string, int>, int> CreateAnfNodeMap(const AkgKernelJsonGenerator &json_generator,
                                                            const string &name) {
  auto json = json_generator.kernel_json();
  std::map<std::pair<std::string, int>, int> node_index_map;

  if (name == graphkernel::kJsonKeyInputDesc) {
    for (size_t i = 0; i < json[name].size(); i++) {
      for (size_t m = 0; m < json[name][i].size(); m++) {
        std::string node_name = json[name][i][m][graphkernel::kJsonKeyInputNodeName];
        int node_index = json[name][i][m][graphkernel::kJsonKeyInputNodeIndex];
        int input_index = json[name][i][m][graphkernel::kJsonKeyInputIndex];
        node_index_map[std::make_pair(node_name, node_index + 1)] = input_index;
      }
    }
  } else {
    for (size_t i = 0; i < json[name].size(); i++) {
      std::string node_name = json[name][i][graphkernel::kJsonKeyOutputNodeName];
      int node_index = json[name][i][graphkernel::kJsonKeyOutputNodeIndex];
      int input_index = json[name][i][graphkernel::kJsonKeyOutputIndex];
      node_index_map[std::make_pair(node_name, node_index + 1)] = input_index;
    }
  }

  return node_index_map;
}

void AkgGpuKernelBuilder::AkgSetCudaGraphKernelMod(const std::vector<AnfNodePtr> &anf_nodes,
                                                   const AnfNodePtr &new_node) {
  std::vector<KernelPackPtr> kernel_pack_list;
  std::vector<std::array<std::vector<size_t>, kNumber3>> input_output_workspace_list;
  for (auto &anf_node : anf_nodes) {
    auto kernel_mod = AnfAlgo::GetKernelMod(anf_node);
    auto akg_kernel_mod = static_cast<AkgGpuKernelMod *>(kernel_mod);
    auto kernel_pack = akg_kernel_mod->GetKernelPack();
    kernel_pack_list.emplace_back(kernel_pack);
    std::array<std::vector<size_t>, kNumber3> input_output_workspace = {
      kernel_mod->GetInputSizeList(), kernel_mod->GetOutputSizeList(), kernel_mod->GetWorkspaceSizeList()};
    input_output_workspace_list.emplace_back(input_output_workspace);
  }
  auto kernel_mod_ptr = std::make_shared<AkgGpuCudaGraphKernelMod>(kernel_pack_list, input_output_workspace_list);
  auto func_graph = common::AnfAlgo::GetCNodeFuncGraphPtr(new_node);

  auto [json_generator, node] = CollectNode(new_node, anf_nodes);

  auto input_node_map = CreateAnfNodeMap(json_generator, graphkernel::kJsonKeyInputDesc);
  auto output_node_map = CreateAnfNodeMap(json_generator, graphkernel::kJsonKeyOutputDesc);

  std::vector<size_t> workspace_list;
  kernel_mod_ptr->init(anf_nodes, func_graph, input_output_workspace_list, workspace_list, input_node_map,
                       output_node_map);

  kernel_mod_ptr->SetInputSizeList(json_generator.input_size_list());
  kernel_mod_ptr->SetOutputSizeList(json_generator.output_size_list());
  kernel_mod_ptr->SetWorkspaceSizeList(workspace_list);

  AnfAlgo::SetKernelMod(kernel_mod_ptr, node.get());
}

void AkgGpuKernelBuilder::AkgSaveJsonInfo(const string &kernel_name, const string &kernel_json) {
  kernel::SaveJsonInfo(kernel_name, kernel_json, kernel::KernelMeta::GetInstance()->kernel_meta_path());
}
}  // namespace kernel
}  // namespace mindspore
