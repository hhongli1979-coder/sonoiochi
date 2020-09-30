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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_TENSOR_HPP_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_TENSOR_HPP_

#include <unordered_map>
#include <vector>
#include <set>
#include <memory>

#include "somas_solver.hpp"
#include "somas_stream.hpp"
#include "somas_node.hpp"

namespace mindspore {
namespace somas {

class SomasNode;
class SomasStream;

// Lifetime type
struct Lifetime {
  size_t start_;
  size_t end_;

  Lifetime(size_t start = 0, size_t end = 0) : start_(start), end_(end) {}
};
using lifetime_t = struct Lifetime;

// Tensor type
enum TensorType {
  kCommonOutput,
  kWorkspace,
  kAtomicAddrCleanInput,
  kGetNextOutput,
  kSummaryInput,
  kRefNodeInput,
  kRefNodeOutput,
  kEventVirtualOutput,
  kGap
};

using SomasNodePtr = std::shared_ptr<SomasNode>;

class SomasTensor {
  // private:
 public:
  // Index
  size_t id_;

  // Source
  SomasNodePtr source_node_;
  SomasStream *source_stream_;

  // Size
  size_t real_size_;
  size_t size_;

  // Attributes
  size_t ll_;  // 0 -> nothing, 1 -> lifelong_, 2 -> semi_lifelong_start_, 3 -> semi_lifelong_end_
  bool lifelong_;
  bool workspace_;
  lifetime_t lifetime_;
  bool output_;
  size_t offset_;

  // Semi-lifelong
  bool semi_lifelong_start_;
  bool semi_lifelong_end_;

  // Ref Overlap
  bool ref_overlap_;

  // Between streams
  bool between_streams_;

  // Destinations
  std::set<SomasNodePtr> destinations_;
  std::set<SomasStream *> destinationStreams_;
  unordered_map<SomasStream *, size_t> max_destination_id_;

  // Solver descriptor
  SomasSolverTensorDesc *solver_tensor_desc_;

  // Gap
  bool gap_;

  // Type
  TensorType type_;

  // Number of constraints for tensor
  size_t num_constraints_;

 public:
  // Constructors/Destructors
  explicit SomasTensor(size_t id, SomasNodePtr source_node, SomasStream *source_stream, size_t real_size, size_t ll = 0,
                       bool workspace = false, bool output = false);
  SomasTensor(const SomasTensor &) = delete;
  SomasTensor &operator=(const SomasTensor &) = delete;
  ~SomasTensor(){};

  // Accessors
  size_t GetId() { return id_; };
  SomasNodePtr GetSourceNode() { return source_node_; };
  SomasStream *GetSourceStream() { return source_stream_; };
  size_t GetRealSize() { return real_size_; };
  size_t GetSize() { return size_; };
  lifetime_t GetLifetime() { return lifetime_; }
  bool IsLifelong() { return lifelong_; }
  bool IsWorkspace() { return workspace_; }
  bool IsOutput() { return output_; }
  size_t GetOffset() { return offset_; }
  bool IsBetweenStreams() { return between_streams_; }
  bool IsSemiLifelongStart() { return semi_lifelong_start_; }
  bool IsSemiLifelongEnd() { return semi_lifelong_end_; }
  bool IsRefOverlap() { return ref_overlap_; }
  bool IsGap() { return gap_; }
  SomasSolverTensorDesc *GetSolverTensorDesc();
  const std::set<SomasNodePtr> &GetDestinations() { return destinations_; }
  const std::set<SomasStream *> &GetDestStreams() { return destinationStreams_; }
  size_t GetMaxDestinationId(SomasStream *stream) { return max_destination_id_[stream]; }

  // Set Offset
  void SetOffset() {
    if (size_ != 0) offset_ = solver_tensor_desc_->offset_;
  };

  // Functions for destinations
  void AddDestination(SomasNodePtr destNode) { destinations_.insert(destNode); }
  void AddDestinationStream(SomasStream *destStream) { destinationStreams_.insert(destStream); }

  bool SameDestStreams(SomasTensor *);

  void ComputeMaxDestinationId();
};
}  // namespace somas
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_TENSOR_HPP_
