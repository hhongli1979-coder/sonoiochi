/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_DEVICE_ASCEND_KERNEL_SELECT_ASCEND_H_
#define MINDSPORE_MINDSPORE_CCSRC_DEVICE_ASCEND_KERNEL_SELECT_ASCEND_H_
#include "ir/anf.h"
#include "kernel/kernel_build_info.h"
#include "session/kernel_graph.h"
namespace mindspore {
namespace device {
namespace ascend {
using KernelGraphPtr = std::shared_ptr<session::KernelGraph>;
using InputIndex = size_t;
using OutputIndex = size_t;
using NodePair = std::pair<AnfNodePtr, InputIndex>;
using OutInfo = std::map<OutputIndex, std::vector<NodePair>>;
enum KernelSelectStatus {
  kNoMatched = -1,
  kStatusAllMatched = 0,
  kStatusReducePrecision = 1,
  kStatusRaisePrecision = 2,
};
class KernelSelecter {
 public:
  KernelSelecter() = default;
  ~KernelSelecter() = default;
  virtual KernelSelectStatus SelectKernelInfo(const CNodePtr &kernel_node,
                                              KernelType kernel_type = KernelType::UNKNOWN_KERNEL_TYPE);

 protected:
  virtual std::shared_ptr<kernel::KernelBuildInfo> ChooseMatchedKernelInfo(
    const CNodePtr &kernel_node, const std::vector<std::shared_ptr<kernel::KernelBuildInfo>> &kernel_info_list);

 private:
  // func of akg grpah kernel select
  void UpdateCurMatchCounts(const kernel::KernelBuildInfo &kernel_build_info, const std::shared_ptr<CNode> &kernel_node,
                            std::vector<int> *const cur_kernelinfo_match_counts);
  string GetPriorityMatchFormat(const CNodePtr &cnode);
  void SelectGraphKernelInfo(const CNodePtr &kernel_node, const FuncGraphPtr &func_graph);
  void UpdateEquivFormat(const std::vector<std::pair<AnfNodePtr, size_t>> &output_index,
                         const std::vector<AnfNodePtr> &node_list, const FuncGraphPtr &func_graph,
                         const FuncGraphManagerPtr &mng);
  void UpdateFormatsAndDtypes(const CNodePtr &kernel_node, const std::vector<AnfNodePtr> &node_list,
                              const std::vector<AnfNodePtr> &input_list, const std::vector<bool> &need_update,
                              const std::vector<std::string> &graph_input_format,
                              const std::vector<TypeId> &graph_input_type);
  // func of select kernel
  KernelSelectStatus SetMatchedKernelInfo(
    const CNodePtr &kernel_node, const std::vector<std::shared_ptr<kernel::KernelBuildInfo>> &kernel_info_list);
  void SelectedExceptionInfo(const CNodePtr &kernel_node,
                             const std::vector<kernel::KernelBuildInfoPtr> &kernel_info_list,
                             const std::vector<kernel::KernelBuildInfoPtr> &aicpu_kernel_info_list);
  bool MatchInferOutputDataType(const CNodePtr &cnode, const kernel::KernelBuildInfo &kernel_build_info);
  bool PriorityChooseItem(const std::vector<int> &cur_item, std::vector<int> *best_item);
  // reduce or raise precision
  void AddSupportMixedPrecisionDataTypeIndex(TypeId data_type, std::vector<int> *support_index);
  void AddKernelInputSupportDataType(const kernel::KernelBuildInfo &kernel_build_info, size_t input_index,
                                     std::vector<int> *support_datatype_index, std::vector<TypeId> *support_datatype);
  void AddKernelOutputSupportDataType(const kernel::KernelBuildInfo &kernel_build_info, size_t output_index,
                                      std::vector<int> *support_datatype_index, std::vector<TypeId> *support_datatype);
  void AddNodeInputDataType(const CNodePtr &kernel_node, size_t input_index,
                            std::vector<int> *node_mix_precision_datatype_index,
                            std::vector<TypeId> *node_mix_precision_datatype);
  void AddNodeOutputDataType(const CNodePtr &kernel_node, size_t output_index,
                             std::vector<int> *node_mix_precision_datatype_index,
                             std::vector<TypeId> *node_mix_precision_datatype);
  void CheckDataTypeInputs(const std::vector<int> &node_mix_precision_datatype_index,
                           const std::vector<TypeId> &node_mix_precision_datatype,
                           const std::map<size_t, std::vector<TypeId>> &kernel_support_datatypes,
                           std::map<size_t, std::vector<int>> *kernel_match_datatype_idx);
  bool RaiseDataTypePrecisionSelect(const std::vector<int> &node_mix_precision_datatype_index,
                                    const std::vector<TypeId> &node_mix_precision_datatype,
                                    const std::map<size_t, std::vector<TypeId>> &kernel_support_datatypes,
                                    std::map<size_t, std::vector<int>> *kernel_match_datatype_idx);
  bool CanDataTypeReduce(const std::vector<int> &datatype_indexes, int check_index,
                         const std::vector<int> &node_mix_precision_datatype_index);
  bool RaiseOrReduceDataTypePrecisionSelect(const std::vector<int> &node_mix_precision_datatype_index,
                                            const std::vector<TypeId> &node_mix_precision_datatype,
                                            const std::map<size_t, std::vector<TypeId>> &kernel_support_datatypes,
                                            std::map<size_t, std::vector<int>> *kernel_match_datatype_idx);
  void AddNodeAndKernelDataType(const CNodePtr &kernel_node, const kernel::KernelBuildInfo &kernel_build_info,
                                std::vector<int> *support_indexes, std::vector<TypeId> *node_mix_precision_datatype,
                                std::vector<TypeId> *support_datatypes,
                                std::vector<int> *node_mix_precision_datatype_index);
  void PrecisionReduce(const std::vector<int> &node_mix_precision_datatype_index,
                       const std::vector<TypeId> &node_mix_precision_datatype,
                       const std::map<size_t, std::vector<TypeId>> &kernel_support_datatype,
                       std::map<size_t, std::vector<int>> *kernel_match_datatype_idx, bool *precision_reduce);
  void PrintRaiseOrReducePrecisionSelectedInfo(
    const CNodePtr &cnode, const std::shared_ptr<kernel::KernelBuildInfo> &selected_kernel_build_info,
    bool precision_reduce);
  std::vector<std::shared_ptr<kernel::KernelBuildInfo>> FilteredKernelInfoByDtype(
    const CNodePtr &cnode, const std::vector<std::shared_ptr<kernel::KernelBuildInfo>> &kernel_info_list);
  std::vector<std::shared_ptr<kernel::KernelBuildInfo>> FilterRaisedOrReducePrecisionMatchedKernelInfo(
    const CNodePtr &cnode, const std::vector<std::shared_ptr<kernel::KernelBuildInfo>> &kernel_info_list,
    bool *precision_reduce);

 protected:
  const float kWegihtBaseScore = 1;
  const float kFeatureMapBaseScore = 10;
};
}  // namespace ascend
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_DEVICE_ASCEND_KERNEL_SELECT_ASCEND_H_
