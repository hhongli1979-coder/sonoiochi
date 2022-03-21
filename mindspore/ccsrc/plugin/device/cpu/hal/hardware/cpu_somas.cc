/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/hal/hardware/cpu_somas.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace device {
namespace ascend {
bool CPUSomas::initialize() { return true; }

std::string CPUSomas::GetDeviceName() const { return "CPU"; }

size_t CPUSomas::GetCommunicationGapSize() const {
  constexpr size_t gap_size = 0;
  return gap_size;
}

size_t CPUSomas::GetAlignSize(size_t original_size) const {
  constexpr size_t alignment = 512;
  size_t aligned_size = (original_size > 0) ? ((original_size + alignment - 1) / alignment) * alignment : 0;
  return aligned_size;
}

bool CPUSomas::GetEnableSomasCacheFlag(const session::KernelGraph *graph) const {
  bool enable_cache = true;
  constexpr size_t cache_node_size_threshold = 3000;
  if (graph->execution_order().size() < cache_node_size_threshold) {
    enable_cache = false;
  }
  return enable_cache;
}

bool CPUSomas::GetEnableExecOrderFlag(const session::KernelGraph *graph) const { return false; }

bool CPUSomas::GetEnableSkipNopNodeFlag(const session::KernelGraph *graph) const { return false; }

std::pair<bool, std::string> CPUSomas::GetSaveGraphsConfig() const {
  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  auto enable_save_graphs = context_ptr->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG);
  auto save_graphs_path = context_ptr->get_param<std::string>(MS_CTX_SAVE_GRAPHS_PATH);
  if (save_graphs_path.empty()) {
    save_graphs_path = ".";
  }
  return std::make_pair(enable_save_graphs, save_graphs_path);
}

std::vector<vector<uint32_t>> CPUSomas::GetStreamGroupInfo(const KernelGraph *graph) const {
  std::vector<vector<uint32_t>> stream_group;
  return stream_group;
}

std::map<std::string, UnReuseType> CPUSomas::GetUnReuseNodeType(const session::KernelGraph *graph) const {
  std::map<std::string, UnReuseType> node_type;
  return node_type;
}

std::map<std::string, UnReuseType> CPUSomas::GetUnReuseNodeName(const session::KernelGraph *graph) const {
  std::map<std::string, UnReuseType> name_type;
  return name_type;
}

bool CPUSomas::InitDevSpecControlInfo(const session::KernelGraph *graph) { return true; }

bool CPUSomas::DevSpecNodeProcess(const session::KernelGraph *graph) { return true; }

}  // namespace ascend
}  // namespace device
}  // namespace mindspore