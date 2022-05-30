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

#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_COMMON_SOMAS_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_COMMON_SOMAS_H_

#include <vector>
#include <string>
#include <map>
#include <utility>
#include <memory>
#include "backend/common/somas/somas.h"

namespace mindspore {
namespace device {
// @todo will delete when old runtime remove
class CommonSomas : public somas::Somas {
 public:
  const size_t GetTotalMemSize() const { return reused_memory_size_; }
  void set_mem_base_addr(uint8_t *mem_base_addr) { mem_base_addr_ = mem_base_addr; }
  uint8_t *GetNodeOutputPtr(const AnfNodePtr &node, size_t index) const;
  uint8_t *GetNodeWorkSpacePtr(const AnfNodePtr &node, size_t index) const;
  std::string SomasMemory() const;
  void DumpSomasMemoryIR(const string &filename) const;
#ifndef ENABLE_SECURITY
  void ConvertToProfilingNode(uint32_t graph_id) const;
#endif

 private:
  bool Initialize() override;
  string GetDeviceName() const override;
  size_t GetCommunicationGapSize() const override;
  size_t GetAlignSize(size_t original_size) const override;

  bool GetDependExecOrderFlag(const session::KernelGraph *graph) const override;
  bool GetSkipNopNodeFlag(const session::KernelGraph *graph) const override;

  std::vector<vector<uint32_t>> GetStreamGroupInfo(const session::KernelGraph *graph) const override;
  std::map<std::string, somas::UnReuseType> GetUnReuseNodeType(const session::KernelGraph *graph) const override;

  bool InitDevSpecControlTensors(const session::KernelGraph *graph) override;
  bool DevSpecNodeProcess(const session::KernelGraph *graph) override;

  void InitSomasEventInfos();
  void IndependentNodeOutputProcess(const session::KernelGraph *graph);
  void NonTaskSplitProcess(const session::KernelGraph *graph);

  std::map<size_t, std::pair<CNodePtr, CNodePtr>> event_map_;
  // Memory base addr
  uint8_t *mem_base_addr_{nullptr};
};
using CommonSomasPtr = std::shared_ptr<CommonSomas>;
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_DEVICE_COMMON_SOMAS_H_
