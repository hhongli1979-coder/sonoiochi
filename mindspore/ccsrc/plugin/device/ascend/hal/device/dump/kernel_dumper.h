/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_DUMP_KERNELDUMPER_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_DUMP_KERNELDUMPER_H_
#include <tuple>
#include <map>
#include <set>
#include <memory>
#include <string>
#include <vector>
#include <functional>

namespace aicpu {
namespace dump {
class OpMappingInfo;
class Task;
}  // namespace dump
}  // namespace aicpu
namespace mindspore {
namespace device {
namespace ascend {
// tuple(op_name, task_id, stream_id, args)
using RuntimeInfo = std::tuple<uint32_t, uint32_t, void *>;
class KernelDumper {
 public:
  ~KernelDumper();
  static KernelDumper &GetInstance() {
    std::call_once(instance_mutex_, []() {
      if (instance_ == nullptr) {
        instance_ = std::shared_ptr<KernelDumper>(new KernelDumper);
      }
    });
    return *instance_;
  }
  void initialize();

  void set_runtime_info(const std::map<std::string, std::shared_ptr<RuntimeInfo>> &runtime_info) {
    runtime_info_map_ = runtime_info;
  }
  void set_end_graph(const std::map<uint32_t, uint32_t> &end_graph_info_map) {
    end_graph_info_map_ = end_graph_info_map;
  }
#ifndef ENABLE_SECURITY
  void LoadDumpInfo();
  void OpDebugRegister();
  void OpDebugUnregister();
#endif
  void UnloadDumpInfo();

 private:
  KernelDumper() = default;
  DISABLE_COPY_AND_ASSIGN(KernelDumper)
  inline static std::shared_ptr<KernelDumper> instance_ = nullptr;
  inline static std::once_flag instance_mutex_;

  void ReleaseDevMem(void **ptr) const noexcept;
#ifndef ENABLE_SECURITY
  bool KernelNeedDump(const CNodePtr &kernel) const;
  void SetOpMappingInfo(NotNull<aicpu::dump::OpMappingInfo *> dump_info) const;
#endif
  void SetOpDebugMappingInfo(const NotNull<aicpu::dump::OpMappingInfo *> dump_info) const;
  void SetOpEndgraphMappingInfo(const NotNull<aicpu::dump::OpMappingInfo *> dump_info) const;
  void ConstructDumpTask(NotNull<const CNodePtr &> kernel, NotNull<aicpu::dump::Task *> dump_task) const;
#ifndef ENABLE_SECURITY
  void GetNeedDumpKernelList(NotNull<std::map<std::string, CNodePtr> *> kernel_map) const;
  static void DumpKernelOutput(const CNodePtr &kernel, void *args, NotNull<aicpu::dump::Task *> task);
  static void DumpKernelInput(const CNodePtr &kernel, void *args, NotNull<aicpu::dump::Task *> task);
#endif
  static std::string StripUniqueId(const std::string node_name);
  static void RtLoadDumpData(const aicpu::dump::OpMappingInfo &dump_info, void **ptr);

  bool initialed_{false};
  const CNodePtr kernel_;
  uint32_t graph_id_;
  uint32_t debug_task_id_;
  uint32_t debug_stream_id_;
  void *op_debug_buffer_addr_;
  void *op_debug_dump_args_;             // TO DO
  bool load_flag_;                       // TO DO
  void *dev_load_mem_;                   // TO DO
  void *dev_unload_mem_;                 // TO DO
  std::vector<std::string> dump_kernel_names_;
  std::map<std::string, std::shared_ptr<RuntimeInfo>> runtime_info_map_;    // TO DO
  std::map<uint32_t, uint32_t> end_graph_info_map_;                           // TO DO
  bool is_op_debug_;
  uint32_t op_debug_mode_;
  string net_name_;
  string iteration_;
  string dump_path_;
};
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_DUMP_KERNELDUMPER_H_
