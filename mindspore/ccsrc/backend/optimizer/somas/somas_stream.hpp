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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_STREAM_HPP_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_STREAM_HPP_

#include "somas_tensor.hpp"
#include "somas_node.hpp"
#include <vector>
#include <set>

namespace mindspore {
namespace somas {
class SomasNode;
class SomasTensor;

class SomasStream {
 private:
  int64_t id_;
  
 public:
  // Attributes mutated in code
  vector<SomasTensor*> tensors_;  				// vector needed for same-stream loop in ConflictComputing()
  std::set<SomasStream*> ancestor_streams_;
  std::set<SomasStream*> ancestor_streams_group_;
 
  // Constructors/Destructors
  SomasStream(int64_t id) { id_ = id; }
  SomasStream(const SomasStream &) = delete;
  SomasStream &operator=(const SomasStream &) = delete;
  ~SomasStream() {}

  // Accessors
  int64_t GetId() { return this->id_; }

  // Ancestor Computing
  void ComputeAncestorStreams();	// Given "ancestors at distance one" information, compute "ancestors at any distance"

  // Check if in group ancestor
  bool HasAncestorStreamGroup(SomasStream *stream) { return (this->ancestor_streams_group_.count(stream) > 0); }
};
}  // namespace somas
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_SOMAS_SOMAS_STREAM_HPP_
