/**
 * Copyright 2020 Huawei Technologies Co., Ltd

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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_TENSOR_MEM_ASSIGNER_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_TENSOR_MEM_ASSIGNER_H_

#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <memory>

#include "backend/optimizer/somas/somas_tensor.h"
#include "backend/optimizer/somas/somas_node.h"
#include "backend/optimizer/somas/somas_stream.h"
#include "backend/optimizer/somas/somas_solver.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "backend/session/kernel_graph.h"
#include "backend/kernel_compiler/tbe/tbe_utils.h"

namespace mindspore {
namespace somas {
class SomasTensorMemAssigner {
 private:
  // Maps
  std::unordered_map<size_t, SomasTensorPtr> tensors_map_;
  std::map<void *, SomasNodePtr> nodes_map_;

  // Vectors
  vector<SomasNodePtr> nodes_list_;
  vector<SomasStreamPtr> streams_list_;
  vector<SomasTensorPtr> tensors_list_;

  // Stream groups
  vector<vector<uint32_t>> streams_groups_;

  // Solver
  std::unordered_map<size_t, SomasSolverTensorDesc *> solver_tensor_desc_list_;
  SomasSolverPtr somas_solver_;

  // Constraints
  std::shared_ptr<Array> cannot_reuse_;

  // Contiguous list
  vector<vector<size_t>> contiguous_tensors_list_;

  // Ref lists
  vector<vector<size_t>> ref_node_constraints_;
  vector<vector<size_t>> ref_overlap_constraints_;

  // Offset
  size_t mem_offset_;

  // Memory base addr
  uint8_t *mem_base_addr_{nullptr};

  // Save debug info
  bool save_graphs_{false};
  std::string save_graphs_path_;

 public:
  // Constructors/Destructors
  SomasTensorMemAssigner() : somas_solver_(nullptr), cannot_reuse_(nullptr), mem_offset_(0) {}
  SomasTensorMemAssigner(const SomasTensorMemAssigner &) = delete;
  SomasTensorMemAssigner &operator=(const SomasTensorMemAssigner &) = delete;
  ~SomasTensorMemAssigner() {}

  // Functionality
  bool Assign();
  bool GetSomasTensorsFromGraph(const session::KernelGraph *graph);
  void PreprocessingConflicts();
  void ComputeConflictPairs();

  // Offset
  size_t GetMemOffset() { return mem_offset_; }

  // Node sort
  static bool NodeSort(SomasNodePtr, SomasNodePtr);

  // Add for mindspore
  size_t GetAllocatedSize() { return mem_offset_; }
  void set_mem_base_addr(uint8_t *mem_base_addr) { mem_base_addr_ = mem_base_addr; }
  uint8_t *GetNodeOutputPtr(const AnfNodePtr &node, size_t index) const;
  uint8_t *GetNodeWorkSpacePtr(const AnfNodePtr &node, size_t index) const;
  void InitBasicInfo(const session::KernelGraph *graph);
  void GetNextOutputProcess(const session::KernelGraph *graph);
  void SummaryInputProcess(const session::KernelGraph *graph);
  void RefNodeProcess(const session::KernelGraph *graph);
  void UnReuseNodeProcess(const session::KernelGraph *graph);
  void GenContiguousList(const session::KernelGraph *graph);
  void DumpSomasBasicIR(const string filename);
  void DumpOfflineIR(const string filename);
  void DumpSomasMemoryIR(const string filename);  // is this used ???
  void DumpSomasMemoryBufferInfoIR(const string filename);
  std::string GetSplitName(const string &scope_name) const;
  SomasTensorPtr CreateGapTensor(size_t gap_tensor_id);
  size_t CalcLowerBound() const;

 private:
  void InitSomasStreamAndNode(const session::KernelGraph *graph);
  void InitSomasOutputAndWorkspaceTensors(const session::KernelGraph *graph);
  void InitSomasInputTensors(const session::KernelGraph *graph);
  void ExportEachMemBufInfo(std::ofstream *ofs, const std::vector<SomasTensorPtr> &tensors, size_t *tensor_index,
                            std::map<int, std::string> *types_map);
};

using SomasTensorMemAssignerPtr = std::shared_ptr<SomasTensorMemAssigner>;
}  // namespace somas
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_TENSOR_MEM_ASSIGNER_H_
