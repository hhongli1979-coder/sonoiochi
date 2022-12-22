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

#include "backend/common/somas/somas_tensor.h"

#include <utility>
#include "backend/common/somas/somas_node.h"
#include "backend/common/somas/somas_stream.h"
#include "backend/common/somas/somas.h"

namespace mindspore {
namespace somas {
size_t SomasNode::forward_min = 65536;
size_t SomasNode::forward_max = 0;
size_t SomasNode::backward_min = 65536;
size_t SomasNode::backward_max = 0;
size_t SomasNode::param_min = 65536;
size_t SomasNode::param_max = 0;

constexpr size_t kAlignBytes = 32;



SomasTensor::SomasTensor(size_t id, SomasNodePtr source_node, SomasStreamPtr source_stream, size_t real_size,
                         LifeLongType lifelong_value)
    : lifelong_value_(lifelong_value),
      type_(kUnknown),
      offset_(0),
      id_(id),
      source_node_(std::move(source_node)),
      source_stream_(std::move(source_stream)),
      original_size_(real_size) {
  const size_t alignment = 512;
  const size_t alignment_complement = 31;
  aligned_size_ = (real_size > 0) ? (real_size + alignment + alignment_complement) / alignment * alignment : 0;
  std::string scope_name = source_node_->scope_full_name_;
  auto index = scope_name.rfind('/');
  if (index != std::string::npos) {
    if (index < scope_name.size() - 1) {
      scope_name = scope_name.substr(index + 1);
    }
  }
  index = scope_name.rfind('-');
  if (index != std::string::npos) {
    scope_name = scope_name.substr(0, index);
  }
  source_op_name_ = scope_name;
  solver_tensor_desc_ = std::make_shared<SomasSolverTensorDesc>(id_, aligned_size_, offset_, false, scope_name);

  ref_overlap_ = false;
  between_streams_ = false;
  contiguous_ = false;
  num_constraints_ = 0;
  offload_control_ = false;
  forward_marker_ = false;
  backward_marker_ = false;
  pt_offload_marker_ = false;
  fwd_ctrl_chk_swapped_out_index = 0;
  bwd_ctrl_swapin_pre_tensor_index = 0;
  secondary_index_ = 0;
}

SomasTensor::SomasTensor(size_t id, string scope_name, SomasStreamPtr source_stream_, size_t real_size,
                         LifeLongType lifelong_value)
  : lifelong_value_(lifelong_value),
    type_(kUnknown),
    offset_(0),
    id_(id),
    source_stream_(std::move(source_stream_)),
    original_size_(real_size) {
  const size_t alignment = 512;
  const size_t alignment_complement = 31;
  aligned_size_ = (real_size > 0) ? (real_size + alignment + alignment_complement) / alignment * alignment : 0;
  auto index = scope_name.rfind('/');
  if (index != std::string::npos) {
    if (index < scope_name.size() - 1) {
      scope_name = scope_name.substr(index + 1);
    }
  }
  index = scope_name.rfind('-');
  if (index != std::string::npos) {
    scope_name = scope_name.substr(0, index);
  }
  source_op_name_ = scope_name;
  solver_tensor_desc_ = std::make_shared<SomasSolverTensorDesc>(id_, aligned_size_, offset_, false, scope_name);

  ref_overlap_ = false;
  between_streams_ = false;
  contiguous_ = false;
  num_constraints_ = 0;
  offload_control_ = false;
  forward_marker_ = false;
  backward_marker_ = false;
  pt_offload_marker_ = false;
  fwd_ctrl_chk_swapped_out_index = 0;
  bwd_ctrl_swapin_pre_tensor_index = 0;
  secondary_index_ = 0;
}

SomasSolverTensorDescPtr SomasTensor::GetSolverTensorDesc() {
  if (contiguous_) {
    solver_tensor_desc_->Update(id_, aligned_size_, offset_, false, num_constraints_, offload_control_, fwd_ctrl_start_swapout_index, bwd_ctrl_swapin_pre_tensor_index, secondary_index_);
  } else {
    solver_tensor_desc_->Update(id_, aligned_size_, offset_, lifelong_value_ == kLifeLongGraphAll, num_constraints_, offload_control_, fwd_ctrl_start_swapout_index, bwd_ctrl_swapin_pre_tensor_index, secondary_index_);
  }
  if (aligned_size_ == 0) {  // ignore zero-size tensors for solver
    return nullptr;
  } else {
    return solver_tensor_desc_;
  }
}

void SomasTensor::ComputeMaxDestinationId() {
  UpdateTensorControlFlag();

  if (offload_control_) {
    for (const auto &node : destinations_) {
      MS_EXCEPTION_IF_NULL(node);
      UpdateTensorMaxForwardDestinations(node);
      UpdateTensorMaxBackwardDestinations(node);
      UpdateTensorMinBackwardDestNode(node);
    }
  }

  for (const auto &node : destinations_) {
    MS_EXCEPTION_IF_NULL(node);
    UpdateTensorMaxDestinations(node);
  }
}

void SomasTensor::UpdateTensorMaxDestinations(const std::shared_ptr<SomasNode> &dst_node) {
  if (dst_node->GetId() > max_destination_id_[dst_node->GetStream()]) {
    max_destination_id_[dst_node->GetStream()] = dst_node->GetId();
    max_destinations_[dst_node->GetStream()] = dst_node;
  }
}

/// ���� offload tensor ���򴫲��е�һ��ʹ�� Tensor ��Ϊ����Ľڵ㼰 ID��
/// \param tensor_dst_node tensor �� Tensor ��Ϊ�����Ŀ��ڵ�
void SomasTensor::UpdateTensorMinBackwardDestNode(const std::shared_ptr<SomasNode> &tensor_dst_node) {
  if (tensor_dst_node->GetId() < offload_source_node_id_ && tensor_dst_node->GetId() > SomasNode::backward_min) {
    offload_source_node_id_ = tensor_dst_node->GetId();
    offload_source_node_ = tensor_dst_node;
  }
}

/// ���� offload Tensor ��Ŀ��ڵ� SomaNode ���·��򴫲����� Tensor �ڶ�Ӧִ�������Ŀ��ڵ㼰 ID��
/// \param tensor_dst_node �� offload Tensor Ϊ����ĵ� SomasNode �ڵ㡣
void SomasTensor::UpdateTensorMaxBackwardDestinations(const std::shared_ptr<SomasNode> &tensor_dst_node) {
  if (tensor_dst_node->GetId() > offload_backward_max_destination_id_[tensor_dst_node->GetStream()]
      && tensor_dst_node->GetId() > SomasNode::backward_min) {
    offload_backward_max_destination_id_[tensor_dst_node->GetStream()] = tensor_dst_node->GetId();
    offload_backward_max_destinations_[tensor_dst_node->GetStream()] = tensor_dst_node;
  }
}


/// ��ȡ Tensor ��ǰ�򴫲������б� SwapMarker �ܿص����нڵ������1��ʹ�ø� Tensor ��Ϊ�����Ŀ��ڵ�� ID��
/// \return ���Ŀ��ڵ�
SomasNodePtr SomasTensor::GetMaxForwardDestNode(){
  SomasNodePtr max_dst_node = nullptr;
  size_t max_node_id = 0;
  for (const auto &dst_map : offload_forward_max_destinations_) {
    const auto &tmp_node = dst_map.second;
    if (tmp_node->GetId() > max_node_id) {
      max_node_id = tmp_node->GetId();
      max_dst_node = tmp_node;
    }
 }
 return max_dst_node;
}

/// ���� offload tensor ���򴫲����������1���� tensor Ϊ����� SomasNode��
/// \return
SomasNodePtr SomasTensor::GetMaxBackwardDestNode(){
  SomasNodePtr max_bwd_dst_node;
  size_t  max_bwd_dst_node_id = 0;
  // control tensors within layer already used
  for (const auto &dst_map : offload_backward_max_destinations_) {
    const auto &tmp_node = dst_map.second;
    if (tmp_node->GetId() > max_bwd_dst_node_id) {
      max_bwd_dst_node_id = tmp_node->GetId();
      max_bwd_dst_node = tmp_node;
    }
  }
  return max_bwd_dst_node;
}

/// ���� Tensor ��Ŀ��ڵ� SomaNode ����ǰ�򴫲����� Tensor �ڶ�Ӧִ������ SwapMarker �ܿص����Ŀ��ڵ㼰 ID��
/// \param tensor_dst_node �� Tensor Ϊ����ĵ� SomasNode �ڵ㡣
void SomasTensor::UpdateTensorMaxForwardDestinations(const std::shared_ptr<SomasNode> &tensor_dst_node) {
  if (tensor_dst_node->GetId() > offload_forward_max_destination_id_[tensor_dst_node->GetStream()]
      && tensor_dst_node->GetId() < SomasNode::forward_max) {
    offload_forward_max_destination_id_[tensor_dst_node->GetStream()] = tensor_dst_node->GetId();
    offload_forward_max_destinations_[tensor_dst_node->GetStream()] = tensor_dst_node;
    // TODO: make sure stream dependency to remove redenancy destination
  }
}

/// ���� SomasTensor �Ĺܿر�ǣ�ֻ�е���ͬʱ�� SwapMarker �� SwapMarkerGrad ����ͬʱ�ܿ�ʱ���ܿر�ǲ�Ϊ�档
void SomasTensor::UpdateTensorControlFlag() {
  offload_control_ = offload_control_ && forward_marker_ && backward_marker_;
}

bool SomasTensor::IsControlledByMarker(){
  return forward_marker_ || backward_marker_ || pt_offload_marker_;
}

void SomasTensor::SetCommonAlignSize() {
  if (type_ == kParameter){
    aligned_size_ = (original_size_ + kMemAlignSize + kAlignBytes - 1) / kMemAlignSize * kMemAlignSize;
    solver_tensor_desc_->is_parameter = true;
  }
}

}  // namespace somas
}  // namespace mindspore
