/**
 * Copyright 2021 Huawei Technologies Co. Ltd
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

#include "plugin/device/cpu/kernel/ctc_beam_search_decoder_cpu_kernel.h"
#include <algorithm>
#include <cmath>
#include <ctime>
#include <mutex>
#include <random>
#include "Eigen/Core"
#include "Eigen/Dense"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace ctc {
template <typename T, typename CTCBeamState, typename CTCBeamComparer>
template <typename Vector>
void ctc::CTCBeamSearchDecoder<T, CTCBeamState, CTCBeamComparer>::Step(const Vector &raw_input) {
  std::vector<T> top_k_logits;
  std::vector<int> top_k_indices;
  // Number of character classes to consider in each step.
  const int max_classes = (this->num_classes_ - 1);
  // Get max coefficient and remove it from raw_input later.
  T max_coeff = raw_input.maxCoeff();
  // Get normalization term of softmax: log(sum(exp(logit[j]-max_coeff))).
  T logsumexp = T(0.0);
  for (int j = 0; j < raw_input.size(); ++j) {
    logsumexp += Eigen::numext::exp(raw_input(j) - max_coeff);
  }
  logsumexp = Eigen::numext::log(logsumexp);
  // Final normalization offset to get correct log probabilities.
  T norm_offset = max_coeff + logsumexp;

  const T label_selection_input_min = -std::numeric_limits<T>::infinity();

  std::unique_ptr<std::vector<BeamEntry *>> branches(leaves_.Extract());
  leaves_.Reset();

  for (BeamEntry *b : *branches) {
    b->oldp = b->newp;
  }
  for (BeamEntry *b : *branches) {
    if (b->parent != nullptr) {  // if not the root
      if (b->parent->Active()) {
        T previous = (b->label == b->parent->label) ? b->parent->oldp.blank : b->parent->oldp.total;
        b->newp.label = LogSumExp(b->newp.label, beam_scorer_->GetStateExpansionScore(b->state, previous));
      }
      b->newp.label += raw_input(b->label) - norm_offset;
    }
    b->newp.blank = b->oldp.total + raw_input(this->blank_index_) - norm_offset;
    b->newp.total = LogSumExp(b->newp.blank, b->newp.label);

    // Push the entry back to the top paths list.
    leaves_.push(b);
  }
  // Grow new leaves
  for (BeamEntry *b : *branches) {
    auto is_candidate = [this](const BeamProbability &prob) {
      return (prob.total > kLogZero<T>() &&
              (leaves_.size() < static_cast<uint32_t>(beam_width_) || prob.total > leaves_.peek_bottom()->newp.total));
    };

    if (!is_candidate(b->oldp)) {
      continue;
    }

    for (int ind = 0; ind < max_classes; ind++) {
      const int label = ind;
      const T logit = raw_input(ind);
      // Perform label selection
      if (logit < label_selection_input_min) {
        continue;
      }
      BeamEntry &c = b->GetChild(label);
      if (!c.Active()) {
        c.newp.blank = kLogZero<T>();
        beam_scorer_->ExpandState(b->state, b->label, &c.state, c.label);
        T previous = (c.label == b->label) ? b->oldp.blank : b->oldp.total;
        c.newp.label = logit - norm_offset + beam_scorer_->GetStateExpansionScore(c.state, previous);
        c.newp.total = c.newp.label;

        if (is_candidate(c.newp)) {
          // Before adding the new node to the beam, check if the beam
          // is already at maximum width.
          if (leaves_.size() == static_cast<uint32_t>(beam_width_)) {
            // Bottom is no longer in the beam search.
            BeamEntry *bottom = leaves_.peek_bottom();
            bottom->newp.Reset();
          }
          leaves_.push(&c);
        } else {
          // Deactivate child.
          c.oldp.Reset();
          c.newp.Reset();
        }
      }
    }
  }
}

template <typename T, typename CTCBeamState, typename CTCBeamComparer>
void ctc::CTCBeamSearchDecoder<T, CTCBeamState, CTCBeamComparer>::Reset() {
  leaves_.Reset();

  // This beam root, and all of its children, will be in memory until
  // the next reset.
  beam_root_.reset(new BeamRoot(nullptr, -1));
  beam_root_->RootEntry()->newp.total = T(0.0);  // ln(1)
  beam_root_->RootEntry()->newp.blank = T(0.0);  // ln(1)

  // Add the root as the initial leaf.
  leaves_.push(beam_root_->RootEntry());

  // Call initialize state on the root object.
  beam_scorer_->InitializaState(&beam_root_->RootEntry()->state);
}

template <typename T, typename CTCBeamState, typename CTCBeamComparer>
uint32_t ctc::CTCBeamSearchDecoder<T, CTCBeamState, CTCBeamComparer>::TopPaths(int n,
                                                                               std::vector<std::vector<int>> *paths,
                                                                               std::vector<T> *log_probs,
                                                                               bool merge_repeated) const {
  MS_EXCEPTION_IF_NULL(paths);
  paths->clear();
  MS_EXCEPTION_IF_NULL(log_probs);
  log_probs->clear();
  MS_EXCEPTION_IF_CHECK_FAIL(n <= beam_width_, "valid beam_width.");
  MS_EXCEPTION_IF_CHECK_FAIL(static_cast<uint32_t>(n) <= leaves_.size(), "valid params.");

  TopN<BeamEntry *, CTCBeamComparer> top_branches(n);
  for (auto it = leaves_.unsorted_begin(); it != leaves_.unsorted_end(); ++it) {
    top_branches.push(*it);
  }
  // O(n * log(n))
  std::unique_ptr<std::vector<BeamEntry *>> branches(top_branches.Extract());

  for (int i = 0; i < n; ++i) {
    BeamEntry *e((*branches)[i]);
    paths->push_back(e->LabelSeq(merge_repeated));
    log_probs->push_back(e->newp.total);
  }
  return 0;
}
}  // namespace ctc

void CTCBeamSearchDecoderCPUKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  node_wpt_ = kernel_node;
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  inputs_type = AnfAlgo::GetInputDeviceDataType(kernel_node, kIndex0);
  sequence_type = AnfAlgo::GetInputDeviceDataType(kernel_node, kIndex1);
  if (sequence_type != kNumberTypeInt32) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', sequence data type not support ";
  }
  inputs_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, kIndex0);
  sequence_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, kIndex1);
  beam_width = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "beam_width");
  top_paths = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "top_paths");
  merge_repeated = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, "merge_repeated");
}

template <typename T>
bool CTCBeamSearchDecoderCPUKernelMod::CTCBeamSearchDecoderDoCompute(const std::vector<AddressPtr> &inputs,
                                                                     const std::vector<AddressPtr> &workspace,
                                                                     const std::vector<AddressPtr> &outputs) {
  const size_t max_time = inputs_shape[kIndex0];
  const size_t batch_size = inputs_shape[kIndex1];
  const size_t num_classes = inputs_shape[kIndex2];
  const size_t seq_length_size = sequence_shape[kIndex0];
  MS_EXCEPTION_IF_CHECK_FAIL(seq_length_size == batch_size, "The size of seq_length != batch_size.");
  MS_EXCEPTION_IF_CHECK_FAIL(beam_width >= 0 && top_paths >= 0 && top_paths <= beam_width,
                             "Valid Attr beam_width and top_paths");

  auto inputs_ptr = reinterpret_cast<T *>(inputs.front()->addr);
  auto seq_len_ptr = reinterpret_cast<int32_t *>(inputs.back()->addr);
  auto log_prob_ptr = reinterpret_cast<T *>(outputs.back()->addr);
  std::fill(log_prob_ptr, log_prob_ptr + (batch_size * static_cast<size_t>(top_paths)), T(0));

  std::vector<typename TTypes<T>::UnalignedConstMatrix> input_list_t;
  input_list_t.reserve(max_time);

  for (size_t idx = 0; idx < max_time; ++idx) {
    input_list_t.emplace_back(inputs_ptr + idx * batch_size * num_classes, batch_size, num_classes);
  }

  typename ctc::CTCBeamSearchDecoder<T>::DefaultBeamScorer beam_scorer_;
  constexpr int batch_size_default = 1;
  ctc::CTCBeamSearchDecoder<T> beam_search(num_classes, beam_width, &beam_scorer_, batch_size_default, merge_repeated);

  Eigen::Tensor<T, 1> input_chip(num_classes);
  auto input_chip_t =
    typename TTypes<T>::Flat(reinterpret_cast<T *>(input_chip.data()), {static_cast<int64_t>(num_classes)});

  std::vector<std::vector<std::vector<int>>> best_paths(batch_size);
  std::vector<T> log_probs;

  // Assumption: the blank index is num_classes - 1
  for (size_t b = 0; b < batch_size; ++b) {
    auto &best_paths_b = best_paths[b];
    best_paths_b.resize(top_paths);
    for (int t = 0; t < seq_len_ptr[b]; ++t) {
      input_chip_t = input_list_t[t].chip(b, 0);
      auto input_bi = Eigen::Map<const Eigen::Array<T, Eigen::Dynamic, 1>>(input_chip_t.data(), num_classes);
      beam_search.Step(input_bi);
    }
    beam_search.TopPaths(top_paths, &best_paths_b, &log_probs, merge_repeated);

    beam_search.Reset();

    for (int bp = 0; bp < top_paths; ++bp) {
      log_prob_ptr[b * top_paths + bp] = log_probs[bp];
    }
  }

  std::vector<int64_t> num_entries(top_paths, 0);
  // Calculate num_entries per path
  for (const auto &batch_s : best_paths) {
    MS_EXCEPTION_IF_CHECK_FAIL((static_cast<int64_t>(batch_s.size()) == top_paths),
                               "top_paths must equal the output numbers of dynamic_output");
    for (int64_t p = 0; p < top_paths; ++p) {
      num_entries[p] += batch_s[p].size();
    }
  }
  // for-loop to store dynamic_output
  for (int64_t p = 0; p < top_paths; ++p) {
    // get the output
    auto p_indices_ptr = reinterpret_cast<int64_t *>(outputs[p]->addr);
    auto p_values_ptr = reinterpret_cast<int64_t *>(outputs[p + top_paths]->addr);
    auto p_shape_ptr = reinterpret_cast<int64_t *>(outputs[p + top_paths * 2]->addr);

    int64_t max_decoded = 0;
    int64_t offset = 0;

    for (int64_t b = 0; b < static_cast<int64_t>(batch_size); ++b) {
      auto &p_batch = best_paths[b][p];
      int64_t num_decoded = p_batch.size();
      max_decoded = std::max(max_decoded, num_decoded);
      if (num_decoded > 0) {
        std::copy_n(p_batch.begin(), num_decoded, p_values_ptr + offset);
      }
      for (int64_t t = 0; t < num_decoded; ++t, ++offset) {
        p_indices_ptr[offset * 2] = b;
        p_indices_ptr[offset * 2 + 1] = t;
      }
    }
    p_shape_ptr[0] = batch_size;
    p_shape_ptr[1] = max_decoded;
  }
  // output shape
  abstract::BaseShapePtrList shapes;
  for (int64_t idx = 0; idx < top_paths; ++idx) {
    const int64_t p_num = num_entries[idx];
    ShapeVector p_indices_shape = {p_num, 2};
    shapes.emplace_back(std::make_shared<abstract::Shape>(p_indices_shape));
  }
  for (int64_t idx = 0; idx < top_paths; ++idx) {
    const int64_t p_num = num_entries[idx];
    ShapeVector p_values_shape = {p_num};
    shapes.emplace_back(std::make_shared<abstract::Shape>(p_values_shape));
  }
  for (int64_t idx = 0; idx < top_paths; ++idx) {
    ShapeVector p_shape_shape = {2};
    shapes.emplace_back(std::make_shared<abstract::Shape>(p_shape_shape));
  }
  ShapeVector log_shape = {static_cast<int64_t>(batch_size), top_paths};
  shapes.emplace_back(std::make_shared<abstract::Shape>(log_shape));
  // out types
  std::vector<TypeId> dtypes(output_num);

  if (!node_wpt_.expired()) {
    auto node_ = node_wpt_.lock();
    for (size_t i = 0; i < output_num; i++) {
      dtypes[i] = AnfAlgo::GetOutputDeviceDataType(node_, i);
    }
    if (!node_) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', node_wpt_(kernel_node) is expired. Error no: " << node_;
    }
    common::AnfAlgo::SetOutputTypeAndDetailShape(dtypes, shapes, node_.get());
  }
  return true;
}

bool CTCBeamSearchDecoderCPUKernelMod::Launch(const std::vector<AddressPtr> &inputs,
                                              const std::vector<AddressPtr> &workspace,
                                              const std::vector<AddressPtr> &outputs) {
  constexpr size_t input_num = 2;
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), input_num, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), output_num, kernel_name_);
  bool result = false;
  switch (inputs_type) {
    case kNumberTypeFloat32:
      result = CTCBeamSearchDecoderDoCompute<float>(inputs, workspace, outputs);
      break;
    case kNumberTypeFloat64:
      result = CTCBeamSearchDecoderDoCompute<double>(inputs, workspace, outputs);
      break;
    default:
      MS_LOG(EXCEPTION) << "For [" << kernel_name_ << "] inputs data type [" << inputs_type << "] not support";
      break;
  }
  return result;
}
std::vector<KernelAttr> CTCBeamSearchDecoderCPUKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list = {KernelAttr()
                                                   .AddInputAttr(kNumberTypeFloat32)
                                                   .AddInputAttr(kNumberTypeInt32)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeFloat32),
                                                 KernelAttr()
                                                   .AddInputAttr(kNumberTypeFloat64)
                                                   .AddInputAttr(kNumberTypeInt32)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeFloat64)};
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, CTCBeamSearchDecoder, CTCBeamSearchDecoderCPUKernelMod);
}  // namespace kernel
}  // namespace mindspore
