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

#include "backend/optimizer/somas/somas_tensor.h"
#include "backend/optimizer/somas/somas_stream.h"
#include "backend/optimizer/somas/somas_node.h"
#include "backend/optimizer/somas/somas_tensor_mem_assigner.h"

namespace mindspore {
namespace somas {
SomasTensor::SomasTensor(size_t id, SomasNodePtr source_node, SomasStreamPtr source_stream, size_t real_size,
                         size_t lifelong_value, bool workspace, bool output)
    : lifelong_value_(lifelong_value),
      workspace_(workspace),
      output_(output),
      type_(kUnknown),
      offset_(0),
      id_(id),
      source_node_(source_node),
      source_stream_(source_stream),
      real_size_(real_size) {
  lifelong_ = false;
  semi_lifelong_start_ = false;
  semi_lifelong_end_ = false;

  switch (lifelong_value) {
    case 1:
      lifelong_ = true;
      break;
    case 2:
      semi_lifelong_start_ = true;
      break;
    case 3:
      semi_lifelong_end_ = true;
      break;
    default:
      break;
  }

  const size_t alignment = 512;
  const size_t alignment_complement = 31;
  size_ = (real_size > 0) ? (real_size + alignment + alignment_complement) / alignment * alignment : 0;
  solver_tensor_desc_ = std::make_shared<SomasSolverTensorDesc>(id_, size_, offset_, false, output);

  ref_overlap_ = false;
  between_streams_ = false;
  gap_ = false;
  num_constraints_ = 0;
}

std::shared_ptr<SomasSolverTensorDesc> &SomasTensor::GetSolverTensorDesc() {
  if (gap_ == true)  // ignore lifelong_ value for gaps given to solver, and pass with real_size_
    solver_tensor_desc_->Update(id_, real_size_, offset_, false, output_, num_constraints_);
  else
    solver_tensor_desc_->Update(id_, size_, offset_, lifelong_, output_, num_constraints_);

  if (size_ == 0)  // ignore zero-size tensors for solver
    return nullptr;
  else
    return solver_tensor_desc_;
}

bool SomasTensor::SameDestStreams(SomasTensorPtr tensor) {
  std::set<SomasStreamPtr> thisDestinationStreams = this->destinationStreams_;
  std::set<SomasStreamPtr> tensorDestinationStreams = tensor->destinationStreams_;

  thisDestinationStreams.erase(this->GetSourceStream());
  tensorDestinationStreams.erase(tensor->GetSourceStream());

  return thisDestinationStreams == tensorDestinationStreams;
}

void SomasTensor::ComputeMaxDestinationId() {
  for (SomasStreamPtr stream : destinationStreams_) max_destination_id_[stream] = 0;

  for (SomasNodePtr node : destinations_)
    if (node->GetId() > max_destination_id_[node->GetStream()]) max_destination_id_[node->GetStream()] = node->GetId();
}
}  // namespace somas
}  // namespace mindspore
