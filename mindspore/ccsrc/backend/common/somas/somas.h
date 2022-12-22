/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd

 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at

 * http://www.apache.org/licenses/LICENSE-2.0

 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
*/

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_H_

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "utils/hash_map.h"
#include "utils/hash_set.h"
#include "plugin/device/ascend/kernel/tbe/tbe_utils.h"
#include "backend/common/somas/somas_node.h"
#include "backend/common/somas/somas_solver_pre.h"
#include "backend/common/somas/somas_stream.h"
#include "backend/common/somas/somas_parameter.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/session/kernel_graph.h"

namespace mindspore {
namespace somas {
class Somas {
 public:
  using SomasStreamPtr = std::shared_ptr<SomasStream>;
  using SomasTensorPtr = std::shared_ptr<SomasTensor>;
  using SomasNodePtr = std::shared_ptr<SomasNode>;
  // Constructors/Destructors
  Somas() = default;
  Somas(const Somas &) = delete;
  Somas &operator=(const Somas &) = delete;
  ~Somas() { mem_base_addr_ = nullptr; }

  bool Allocate(const session::KernelGraph *graph);
  bool PostAllocate(const session::KernelGraph *graph);
  bool TTOffloadEnabled() const {return std::getenv("tt_offload") != nullptr;}
  bool GetFirstMarkerAsControllerOpFlag() const {return std::getenv("first_marker_as_controller_op") != nullptr;}
  size_t GetThresholdForFilteringSmallParam() const {return std::stoi(std::getenv("p_size_threshold") != nullptr ?
                                                    std::getenv("p_size_threshold") : "0");}
  // size_t GetTotalMemSize() { return mem_offset_; }
  size_t GetTotalMemSize() { return offload_mem_offset_; }
  void set_mem_base_addr(uint8_t *mem_base_addr) { mem_base_addr_ = mem_base_addr; }
  uint8_t *GetNodeOutputPtr(const AnfNodePtr &node, size_t index) const;
  uint8_t *GetNodeWorkSpacePtr(const AnfNodePtr &node, size_t index) const;

  std::string SomasInfo(bool calc_hash = false) const;
  std::string SomasMemory() const;
  void DumpSomasInfoIR(const string filename) const;
  void DumpSomasMemoryIR(const string &filename) const;

  static bool NodeSort(const SomasNodePtr &node1, const SomasNodePtr &node2);
#ifndef ENABLE_SECURITY
  void ConvertToProfilingNode(uint32_t graph_id) const;
#endif

  // 所有 SwapMarker 算子
  std::vector<SomasNodePtr> forward_control_nodes_list_;
  // 所有 SwapMarkerGrad 算子
  std::vector<SomasNodePtr> backward_control_nodes_list_;
  // 所有 SwapParamMarker 算子
  std::vector<SomasNodePtr> param_control_nodes_list_;

  std::vector<std::vector<SomasTensorPtr>> swap_marker_can_start_swapout_paras;
  std::vector<std::vector<SomasTensorPtr>> swap_marker_should_chk_swapped_out_paras;
  std::vector<std::vector<SomasTensorPtr>> swap_marker_can_start_swapin_paras;
  std::vector<std::vector<SomasTensorPtr>> marker_grad_can_start_swapin_paras;
  std::vector<std::vector<SomasTensorPtr>> marker_grad_should_chk_swapped_in_paras;
//  std::vector<std::vector<SomasTensorPtr>> para_marker_can_start_swapout_paras;
//  std::vector<std::vector<SomasTensorPtr>> param_marker_should_chk_swapped_in_paras;
//  std::vector<std::vector<SomasTensorPtr>> para_marker_can_start_swapin_paras;
//  std::vector<std::vector<SomasTensorPtr>> marker_grad_can_start_swapout_paras;

  std::vector<std::vector<SomasTensorPtr>> swap_marker_can_start_swapout_tensors;
  std::vector<std::vector<SomasTensorPtr>> swap_marker_should_chk_swapped_out_tensors_post;
  std::vector<std::vector<SomasTensorPtr>> marker_grad_can_start_swapin_tensors_pre;
  std::vector<std::vector<SomasTensorPtr>> marker_grad_should_chk_swapped_in_tensors;

  std::map<size_t, device::DeviceAddress*> para_id_to_device_map_;
  std::map<size_t, AnfNodePtr> para_id_to_src_anf_node_map_;
  std::map<SomasNodePtr, AnfNodePtr> somas_node_ptr_to_cnode_ptr;
  std::map<size_t, size_t> tensor_id_to_para_id_map_;
  std::map<size_t, size_t> para_id_to_tensor_id_map_;
  // {para_tensor_id: [reuse_tensor_id1, reuse_tensor_id2, ...]}
  std::map<size_t, vector<size_t>> pt_reuse_mapping_;
  std::map<size_t, vector<size_t>> tt_reuse_mapping_;
  // {offset: [tensor_id1, tensor_id2]}

 private:
  std::vector<DynamicBitSet> reuse_matrix_;
  // hash id
  std::string hash_id_;
  // Maps
  mindspore::HashMap<size_t, SomasTensorPtr> tensors_map_;
  std::map<void *, std::vector<SomasNodePtr>> nodes_map_;
  std::map<void *, vector<SomasParameterPtr>> parameters_map_;
  mindspore::HashMap<size_t, SomasNodePtr> nodes_id_map_;

  // Vectors
  std::vector<SomasNodePtr> nodes_list_;
  std::vector<SomasStreamPtr> streams_list_;
  std::vector<SomasTensorPtr> tensors_list_;
  std::vector<SomasParameterPtr> parameters_list_;

  // Stream groups
  std::vector<vector<uint32_t>> streams_groups_;

  // event info map
  std::map<size_t, std::pair<CNodePtr, CNodePtr>> event_map_;

  // Solver
  // Map: {tid0: SomasSolverTensorDescPtr1, tid1: SomasSolverTensorDescPtr1, ...}
  TensorsDescMap solver_tensor_desc_map_;
  SomasSolverPrePtr somas_solver_;

  // Contiguous list, 通信节点的 I/O tensor列表，如：
  // [[1,2],[3,5],[10,101],[4,6], [5,9],[1001,15],....] 表示：
  // ComOp1 的输入 TensorID为 [1,2],   输出 TensorID 为：[3,5];
  // ComOp2 的输入 TensorID为 [10,101],输出 TensorID 为：[4,6]
  // ComOp3 的输入 TensorID为 [5,9],   输出 TensorID 为：[1001,15]
  std::vector<vector<size_t>> contiguous_tensors_list_;

  // Ref lists,ref_node_constraints_ 记录参考节点输入输出 Tensor ID构成的 list，如
  // [[2,4],[9, 15], [28,32,33],[501,502,504],....], Split/SplitV 算子对应节点的输入输出可能是一对多个Tensor。
  // [2,4]表示 RefNode1 的I/O Tensor ID 为 2,4；[9,15]表示 RefNode2 的I/O Tensor ID为9,15;
  // [23,32,33] 表示 RefNode3 的I/O Tensor ID为 23,32、33；...
  std::vector<vector<size_t>> ref_node_constraints_;
  std::vector<vector<size_t>> ref_overlap_constraints_;

  std::vector<size_t> ref_node_yets_;

  // 动态内存最大偏移量
  size_t mem_offset_{0};

  // total Offset include offloading
  // (offload_mem_offset_ - mem_offset_) is memory for offloading to HBM
  // 优先 offload 到 DDR，DDR写满后，剩余的 offload 到 HBM；此字段记录 HBM起始 offload 偏移；
  size_t offload_mem_offset_{0};

  // Memory base addr
  uint8_t *mem_base_addr_{nullptr};

  // Save debug info
  bool save_graphs_{false};
  std::string save_graphs_path_;

  // statistic info
  size_t upper_bound_{0};
  size_t lower_bound_{0};
  size_t workspace_total_size_{0};
  size_t comm_input_total_size_{0};
  size_t comm_output_total_size_{0};
  size_t lifelong_all_total_size_{0};
  size_t lifelong_start_total_size_{0};
  size_t lifelong_end_total_size_{0};

  bool InitSomasTensors(const session::KernelGraph *graph);
  void InitBasicInfo(const session::KernelGraph *graph);
  void InitSomasStreamAndNode(const session::KernelGraph *graph);
  void InitSomasOutputAndWorkspaceTensors(const session::KernelGraph *graph);
  void InitSomasInputTensors(const session::KernelGraph *graph);
  void InitSomasEventInfos();
  void GetNextOutputProcess(const session::KernelGraph *graph);
  void IndependentNodeOutputProcess(const session::KernelGraph *graph);
#ifndef ENABLE_SECURITY
  void SummaryInputProcess(const session::KernelGraph *graph);
#endif
  void RefNodeProcess(const session::KernelGraph *graph);
  void YetAnotherRefNodeProcess(const session::KernelGraph *graph);
  void NonTaskSplitProcess(const session::KernelGraph *graph);
  void UnReuseNodeProcess(const session::KernelGraph *graph);
  SomasTensorPtr CreateGapTensor(size_t gap_tensor_id);
  void GenContiguousList(const session::KernelGraph *graph);
  bool CalcOffloadMemoryInfo();

  void ComputeConflictPairs();

  bool Assign(const session::KernelGraph *graph);

  std::string Offline() const;
  void DumpOfflineIR(const string filename) const;
  std::string GetSplitName(const string &scope_name) const;
  size_t CalcLowerBound() const;
  void GenGraphStatisticInfo();
  SomasParameterPtr GetSomasParameter(const AnfNodePtr &node, size_t index);
  SomasParameterPtr CreateSomasParameter(const AnfNodePtr &node, size_t index);
  void InitCommonNodeInputs(bool is_all_nop_node, const CNodePtr &kernel);
  void InitAtomicCleanInputs(bool is_all_nop_node, const CNodePtr &kernel);
  void ComputeOneTensorConflicts(const std::shared_ptr<SomasTensor> &calc_tensor,
                                 const std::vector<SomasTensorPtr> &all_tensors_list,
                                 const vector<DynamicBitSet> &nodes_dependency,
                                 std::vector<DynamicBitSet> *tensor_relation) const;
  void ComputeMultiTensorConflicts(const std::vector<SomasTensorPtr> &calc_tensors_list,
                                   const std::vector<SomasTensorPtr> &all_tensors_list,
                                   const vector<DynamicBitSet> &nodes_dependency,
                                   std::vector<DynamicBitSet> *tensor_relation) const;
  void UpdateTensorDestinations();
  void UpdateRefTensorsConflict();
  void UpdateRefOverlapTensorsConflicts();
  void UpdateRefTensorsOffset();
  void UpdateControlNode();
  void UpdateContiguousTensorsOffset(const std::map<size_t, size_t> &contiguous_ref_list_map);
  void DumpParameters(std::ostringstream &oss) const;
  void DumpTensors(std::ostringstream &oss) const;
  void DumpNodes(std::ostringstream &oss) const;
  std::map<size_t, size_t> GetContiguousListContainRefTensor();
  std::map<size_t, size_t> GetRefTensorsInContiguousList();
  bool SaveSomasResult(const session::KernelGraph *graph);
  bool VerifySomasResult(const session::KernelGraph *graph, const nlohmann::json &somas_json) const;
  bool LoadSomasResult(const session::KernelGraph *graph, const string &filename);
  bool UpdateTensorsOffset(const std::vector<nlohmann::json> &tensors_json);
  bool CalcSomasModelHash(const session::KernelGraph *graph);
  bool LoadSomasCache(const session::KernelGraph *graph);
  SomasStreamPtr GetSomasStream(size_t stream_id) const;
  SomasNodePtr GetSomasNode(size_t node_id) const;

  SomasStreamPtr GetOrCreateCNodeStream(const std::shared_ptr<CNode> &kernel);
  void UpdateSomasNodeOffloadInfo(size_t node_index, const std::shared_ptr<CNode> &kernel,
                                  std::shared_ptr<SomasNode> &node) const;
  std::shared_ptr<SomasNode>  CreateSomasNodeFromCNode(size_t &node_index, const NodeType &type, SomasStreamPtr &stream,
                                                       std::shared_ptr<CNode> &c_node);

  std::shared_ptr<SomasTensor>
  CreateOneOutputTensorOfCNode(int output_index, const size_t &tensor_size, const CNodePtr &kernel, size_t &tensor_index) const;

  void CreateOutputTensorsOfCNode(const CNodePtr &c_node, size_t &tensor_index);

  void CreateWorkSpaceTensorsOfCNode(const CNodePtr &c_node, size_t &tensor_index);

  session::KernelWithIndex GetIthInputKernelOfCNode(size_t i, bool is_all_nop_node, const CNodePtr &kernel) const;

  void HandleNonRealPreNode(const CNodePtr &kernel, size_t i, size_t &real_input_index,
                            session::KernelWithIndex prenode_with_index);

  std::shared_ptr<SomasNode> GetIthInputSomasNodeOfCNode(const CNodePtr &kernel, size_t i, bool is_all_nop_node);

  void SetInputSomasTensorOffloadFlags(vector<SomasNodePtr> &somas_nodes_of_cur_cnode,
                                       std::shared_ptr<SomasTensor> &input_somas_tensor) const;

  void UpdateInputSomasTensorDestinationsAndLifeTime(vector<SomasNodePtr> &somas_nodes_of_cur_cnode,
                                                     std::shared_ptr<SomasTensor> &input_somas_tensor) const;

  void UpdateSomasNodeAndStreamAncestors(std::shared_ptr<SomasNode> &first_somas_node_of_cur_cnode,
                                         std::shared_ptr<SomasNode> &pre_somas_node,
                                         std::shared_ptr<SomasTensor> &input_somas_tensor) const;

  void UpdateNodeAncestors();

  void GetIndexOfSwapMarkerAfterWhichTensorForwardLifeOver(const SomasTensorPtr &tensor, size_t op_code_,
                                                           std::map<std::string, size_t> &secondary_index_map);

  void GetIndexOfSwapMarkerAfterWhichTensorWillProduce(const SomasTensorPtr &tensor);

  void FindTensorBackwardSwapInStartIndex(const SomasTensorPtr &tensor);

  void FindTensorBackwardSwapInEndIndex(const SomasTensorPtr &tensor);

  bool AllCalcTensorDestNodesInDependencyOfTargetTensorSrcNode(const std::shared_ptr<SomasTensor> &calc_tensor,
                                                               size_t target_tensor_src_node_id,
                                                               const vector<DynamicBitSet> &nodes_dependency) const;

  bool AllCalcTensorMaxFwdDestNodesInDependencyOfTargetTensorSrcNode(const std::shared_ptr<SomasTensor> &calc_tensor,
                                                                     const std::shared_ptr<SomasTensor> &target_tensor,
                                                                     const vector<DynamicBitSet> &nodes_dependency) const;

  bool AllTargetTensorMaxBwdDestNodesInDependencyOfCalcTensorSrcNode(
    const std::shared_ptr<SomasTensor> &calc_tensor,
    const std::shared_ptr<SomasTensor> &target_tensor,
    const vector<DynamicBitSet> &nodes_dependency) const;

  bool AreTwoMarkedTensorsLifeTimeOverLapped(const std::shared_ptr<SomasTensor> &calc_tensor,
                                             const std::shared_ptr<SomasTensor> &target_tensor) const;

  void CreateExtraTensorsFromParameters();

  void UpdateParaTensorInfoAccordingToOtherNodes(SomasTensorPtr para_tensor, size_t para_id, size_t first_dest_node_id);

    vector<DynamicBitSet> CalculateSomasNodesDependency();

    void CalculateTensorReuseMatrix(const vector<DynamicBitSet> &nodes_dependency);

    void AssignAddressPtrForAllParameters();

    void UpdateParaTensorLifeTime(SomasTensorPtr para_tensor);

    size_t FindMarkerStreamGroup() const;

    bool TensorStreamInMarkerStreamGroup(const std::shared_ptr<SomasTensor> &tensor) const;

    bool AllParaTensorDestNodesDependOnAllCalcTensorDestNode(const std::shared_ptr<SomasTensor> &tensor,
                                                             std::shared_ptr<SomasTensor> para_tensor,
                                                             const vector<DynamicBitSet> &nodes_dependency) const;

        bool AllCalcTensorDestNodesInDependencyOfTargetTensorDestNode(const std::shared_ptr<SomasTensor> &calc_tensor,
                                                                  const std::shared_ptr<SomasTensor> &target_tensor,
                                                                  const vector<DynamicBitSet> &nodes_dependency) const;

    void UpdateTensorSwapParamMarkerControlFlags();

    void AssignPTReuseTensorToMarkerNode();

    std::pair<size_t, size_t> GetPTReuseMemLifeRange(vector<size_t> &reused_tensor_ids);

    size_t FindMarkerNodeCheckingParaTensorSwappedOutDone(std::shared_ptr<SomasTensor> para_tensor, size_t reuse_mem_start);

    size_t FindMarkerNodeStartSwappingInParaTensor(std::shared_ptr<SomasTensor> para_tensor, size_t reuse_mem_end);

    size_t FindMarkerNodeStartSwappingOutParaTensor(std::shared_ptr<SomasTensor> para_tensor, size_t pre_marker_node_id,
                                                    size_t interval=1);

    bool FindMarkerNodeCheckingSwapInParaTensorDone(SomasTensorPtr para_tensor,
                                                    size_t id_of_bwd_ctrl_node_start_swapping_in_para);

//    bool FindParaMarkerNodeStartSwappingOutParaTensor(SomasTensorPtr para_tensor);

    size_t CopyPTReuseParaTensorMetadataToBuffer(int64_t *meta_buffer, size_t &pos);
    
    size_t  GetTensorActualAlignedSize(SomasTensorPtr tensor);

    void GetParaReuseMappingFromTensorOffsetAfterSomasSolved();

    void PrintNormalTensorOffloadInfo(uint32_t graph_id);

    void PrintPTReuseInfo(uint32_t graph_id);

    std::pair<size_t, size_t> GetTTOffloadMaxTensorSizeAndTotalSize();

    std::pair<size_t, size_t> GetPTOffloadMaxParaSizeAndTotalParaSize();

    size_t CopyTTReuseTensorMetadataToBuffer(int64_t *meta_buffer, size_t &pos);
  };

using SomasPtr = std::shared_ptr<Somas>;
}  // namespace somas
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_H_
