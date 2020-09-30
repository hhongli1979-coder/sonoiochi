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

#include "somas_tensor.hpp"
#include "somas_stream.hpp"
#include "somas_node.hpp"
#include "somas_tensor_mem_assigner.hpp"

namespace mindspore {
namespace somas {

SomasTensor::SomasTensor(size_t id, SomasNodePtr source_node, SomasStream *source_stream, size_t real_size, size_t ll,
                         bool workspace, bool output)
    : id_(id),
      source_node_(source_node),
      source_stream_(source_stream),
      real_size_(real_size),
      ll_(ll),
      workspace_(workspace),
      output_(output),
      offset_(0) {
  lifelong_ = false;
  semi_lifelong_start_ = false;
  semi_lifelong_end_ = false;

  switch (ll) {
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

  size_ = (real_size > 0) ? (real_size + 512 + 31) / 512 * 512 : 0;
  solver_tensor_desc_ = new SomasSolverTensorDesc(id_, size_, offset_, false, output);

  ref_overlap_ = false;
  between_streams_ = false;
  gap_ = false;
  num_constraints_ = 0;
}

SomasSolverTensorDesc *SomasTensor::GetSolverTensorDesc() {
  if (gap_ == true)  // ignore lifelong_ value for gaps given to solver, and pass with real_size_
    solver_tensor_desc_->Update(id_, real_size_, offset_, false, output_, num_constraints_);
  else
    solver_tensor_desc_->Update(id_, size_, offset_, lifelong_, output_, num_constraints_);

  if (size_ == 0)  // ignore zero-size tensors for solver
    return nullptr;
  else
    return solver_tensor_desc_;
}

bool SomasTensor::SameDestStreams(SomasTensor *tensor) {
  set<SomasStream *> thisDestinationStreams = this->GetDestStreams();
  set<SomasStream *> tensorDestinationStreams = tensor->GetDestStreams();

  thisDestinationStreams.erase(this->GetSourceStream());
  tensorDestinationStreams.erase(tensor->GetSourceStream());

  return thisDestinationStreams == tensorDestinationStreams;
}

void SomasTensor::ComputeMaxDestinationId() {
  for (SomasStream *stream : this->GetDestStreams()) this->max_destination_id_[stream] = 0;

  for (SomasNodePtr node : this->GetDestinations())
    if (node->GetId() > this->max_destination_id_[node->GetStream()])
      this->max_destination_id_[node->GetStream()] = node->GetId();
}

}  // namespace somas
}  // namespace mindspore
