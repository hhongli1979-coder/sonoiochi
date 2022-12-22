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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_TENSOR_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_TENSOR_H_

#include <memory>
#include <set>
#include <vector>

#include "utils/hash_map.h"
#include "backend/common/somas/somas_node.h"
#include "backend/common/somas/somas_solver_pre.h"
#include "backend/common/somas/somas_stream.h"

namespace mindspore {
namespace somas {
class SomasNode;
class SomasStream;

// Lifetime type
struct Lifetime {
  size_t start_;
  size_t end_;

  explicit Lifetime(size_t start = 0, size_t end = 0) : start_(start), end_(end) {}
};
using lifetime_t = struct Lifetime;

// Tensor type
enum TensorType {
  kCommon,
  kOutputOnly,
  kWorkspace,
  kGetNextOutput,
  kSummaryInput,
  kRefNodeInput,
  kRefNodeOutput,
  kEventVirtualOutput,
  kParameter,
  kUnknown
};

enum LifeLongType {
  kLifeLongNone,        // life time is from tensor start to tensor end
  kLifeLongGraphAll,    // life time is  from graph start to graph end
  kLifeLongGraphStart,  // life time is  from graph start to tensor end
  kLifeLongGraphEnd     // life time is  from tensor start to graph end
};

using SomasNodePtr = std::shared_ptr<SomasNode>;
using SomasStreamPtr = std::shared_ptr<SomasStream>;

class SomasTensor {
 public:
//  using SomasNodePtr = std::shared_ptr<SomasNode>;
//  using SomasStreamPtr = std::shared_ptr<SomasStream>;
  using SomasTensorPtr = std::shared_ptr<SomasTensor>;

  size_t aligned_size_{0};
  LifeLongType lifelong_value_;

  bool between_streams_;
  // 通信节点的I/O Tensor 此属性为 true，其余为 false。
  bool contiguous_;
  // 当 SomasTensor 同时是 SwapMarker 和 SwapMarkerGrad 算子管控的节点的输入时，此属性才为真。
  bool offload_control_;
  //前向过程最后一个以该 Tensor为输入的节点的ID < max(id of SwapMarker)时，标记为真。
  bool forward_marker_;
  //当 SomasTensor 为 SwapMarkerGrad 算子管控节点的输入时，标记为真。
  bool backward_marker_;
  //当 SomasTensor 为 SwapParamMarker 算子管控节点的输入时，标记为真。
  bool pt_offload_marker_;

  std::string source_op_name_;

  lifetime_t lifetime_;
  TensorType type_;

  size_t offset_{0};

  std::set<size_t> destination_nodes_;
  std::set<SomasNodePtr> destinations_;
  std::set<SomasStreamPtr> destinationStreams_;
  mindspore::HashMap<SomasStreamPtr, SomasNodePtr> max_destinations_;
  // 前向传播过程 Tensor 在对应执行流最大目标节点
  mindspore::HashMap<SomasStreamPtr, SomasNodePtr> offload_forward_max_destinations_;
  // 后向传播过程 Tensor 在对应执行流最大目标节点
  mindspore::HashMap<SomasStreamPtr, SomasNodePtr> offload_backward_max_destinations_;
  // 后向传播中第一个使用 Tensor 作为输入的节点（只有是 offload tensor 该属性才会被设置）
  SomasNodePtr offload_source_node_;
  size_t fwd_ctrl_chk_swapped_out_index;
  size_t bwd_ctrl_index_should_chk_swapped_in;
  size_t fwd_ctrl_start_swapout_index;
  size_t bwd_ctrl_swapin_pre_tensor_index;
  size_t secondary_index_;
  vector<size_t> consumer_list_;

  // Constructors/Destructors
  explicit SomasTensor(size_t id, string scop_name, SomasStreamPtr source_stream, size_t real_size,
                       LifeLongType lifelong_value = kLifeLongNone);
  explicit SomasTensor(size_t id, SomasNodePtr source_node, SomasStreamPtr source_stream, size_t real_size,
                       LifeLongType lifelong_value = kLifeLongNone);
  SomasTensor(const SomasTensor &) = delete;
  SomasTensor &operator=(const SomasTensor &) = delete;
  ~SomasTensor() = default;

  // Accessors
  const size_t &GetId() const { return id_; }
  SomasNodePtr GetSourceNode() const { return source_node_; }
  SomasStreamPtr GetSourceStream() const { return source_stream_; }
  void SetSourceStream(SomasStreamPtr src_stm) { source_stream_ = src_stm; }
  void SetSourceNode(SomasNodePtr src_node) { source_node_ = src_node; }
  
  const size_t &GetOriginalSize() const { return original_size_; }
  const size_t &GetAlignedSize() const { return aligned_size_; }
  const size_t &GetNumConstraints() const { return num_constraints_; }
  bool IsLifelong() const { return lifelong_value_ == kLifeLongGraphAll; }
  bool IsWorkspace() const { return type_ == kWorkspace; }
  bool IsOutputOnly() const { return type_ == kOutputOnly; }
  bool IsParameter() { return type_ == kParameter; }
  void SetParaId(size_t para_id_){ para_id = para_id_; }
  size_t GetParaId(){return para_id;}
  size_t GetOffset() const { return offset_; }
  bool IsBetweenStreams() const { return between_streams_; }
  bool IsSemiLifelongStart() const { return lifelong_value_ == kLifeLongGraphStart; }
  bool IsSemiLifelongEnd() const { return lifelong_value_ == kLifeLongGraphEnd; }
  bool IsRefOverlap() const { return ref_overlap_; }

  // Computing functions
  void SetOffset() {
    if (aligned_size_ != 0) {
      offset_ = solver_tensor_desc_->offset_;
    }
  }
  SomasSolverTensorDescPtr GetSolverTensorDesc();
  size_t num_constraints_{0};
  void ComputeMaxDestinationId();
  SomasNodePtr GetMaxForwardDestNode();
  SomasNodePtr GetMaxBackwardDestNode();
  bool IsControlledByMarker();
  void SetCommonAlignSize();

 private:
  bool ref_overlap_;
  bool is_parameter{false};
//  size_t num_constraints_{0};
  mindspore::HashMap<SomasStreamPtr, size_t> max_destination_id_;
  // Tensor 在对应执行流中，前向过程最大目标节点 ID
  mindspore::HashMap<SomasStreamPtr, size_t> offload_forward_max_destination_id_;
  // Tensor 在对应执行流中，后向过程最大目标节点 ID
  mindspore::HashMap<SomasStreamPtr, size_t> offload_backward_max_destination_id_;
  // 后向传播中第一个使用 Tensor 作为输入的节点 ID。
  size_t offload_source_node_id_{65536};
  
  const size_t id_{0};
  size_t para_id{0};
  SomasNodePtr source_node_;
  SomasStreamPtr source_stream_;
  const size_t original_size_{0};

  SomasSolverTensorDescPtr solver_tensor_desc_;
  void UpdateTensorControlFlag();

  void UpdateTensorMaxForwardDestinations(const std::shared_ptr<SomasNode> &tensor_dst_node);

  void UpdateTensorMaxBackwardDestinations(const std::shared_ptr<SomasNode> &tensor_dst_node);

  void UpdateTensorMinBackwardDestNode(const std::shared_ptr<SomasNode> &tensor_dst_node);

  void UpdateTensorMaxDestinations(const std::shared_ptr<SomasNode> &dst_node);
};
using SomasTensorPtr = std::shared_ptr<SomasTensor>;
}  // namespace somas
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_TENSOR_H_
