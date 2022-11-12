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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_CTC_BEAM_SEARCH_DECODER_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_CTC_BEAM_SEARCH_DECODER_CPU_KERNEL_H_

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <vector>
#include "Eigen/Core"
#include "Eigen/Dense"
#include "kernel/common_utils.h"
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/device/cpu/kernel/eigen/eigen_common_utils.h"
#include "plugin/factory/ms_factory.h"
#include "unsupported/Eigen/CXX11/Tensor"

namespace mindspore {
namespace kernel {
namespace ctc {
// infinity definitation
template <class T>
constexpr T kLogZero() {
  return -std::numeric_limits<T>::infinity();
}

// Add logarithmic probabilities using:
// ln(a + b) = ln(a) + ln(1 + exp(ln(b) - ln(a)))
// The two inputs are assumed to be log probabilities.
template <typename T>
inline T LogSumExp(T log_prob_1, T log_prob_2) {
  // const T kLogZero = -std::numeric_limits<T>::infinity();
  // Always have 'b' be the smaller number to avoid the exponential from
  // blowing up.
  if (log_prob_1 == kLogZero<T>()) {
    return log_prob_2;
  } else if (log_prob_2 == kLogZero<T>()) {
    return log_prob_1;
  } else {
    return (log_prob_1 > log_prob_2) ? log_prob_1 + log1pf(expf(log_prob_2 - log_prob_1))
                                     : log_prob_2 + log1pf(expf(log_prob_1 - log_prob_2));
  }
}

// interface for ctc decoder
template <class T>
class CTCDecoder {
 public:
  typedef Eigen::Map<const Eigen::ArrayXi> SequenceLength;
  typedef Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>> Input;
  typedef std::vector<std::vector<int>> Output;
  typedef Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>> ScoreOutput;

  CTCDecoder(int num_classes, int batch_size, bool merge_repeated)
      : num_classes_(num_classes),
        blank_index_(num_classes - 1),
        batch_size_(batch_size),
        merge_repeated_(merge_repeated) {}

  virtual ~CTCDecoder() {}

  int batch_size() { return batch_size_; }
  int num_classes() { return num_classes_; }

 protected:
  int num_classes_;
  int blank_index_;
  int batch_size_;
  bool merge_repeated_;
};

template <typename T, typename CTCBeamState>
class BaseBeamScorer {
 public:
  virtual ~BaseBeamScorer() {}
  virtual void InitializaState(CTCBeamState *root) const {}
  virtual void ExpandState(const CTCBeamState &from_state, int from_label, CTCBeamState *to_state, int to_label) const {
  }
  virtual void ExpandStateEnd(CTCBeamState *state) const {}
  virtual T GetStateExpansionScore(const CTCBeamState &state, T previous_score) const { return previous_score; }
  virtual T GetStateEndExpansionScore(const CTCBeamState &state) const { return T(0); }
};

// This simple class finds the top n elements of an incrementally provided set
// of elements which push one at a time
template <class T, class Cmp = std::greater<T>>
class TopN {
 public:
  enum State { UNORDERED, BOTTOM_KNOWN, HEAP_SORTED };
  using UnsortedIterator = typename std::vector<T>::const_iterator;
  // 'limit' is the maximum number of top results to return.
  explicit TopN(size_t limit) : TopN(limit, Cmp()) {}
  TopN(size_t limit, const Cmp &cmp) : limit_(limit), cmp_(cmp) {}

  size_t limit() const { return limit_; }

  // Number of elements currently held by this TopN object.
  size_t size() const { return std::min(elements_.size(), limit_); }

  bool empty() const { return size() == 0; }

  void reserve(size_t n) { elements_.reserve(std::min(n, limit_ + 1)); }

  void push(const T &v) { push(v, nullptr); }

  void push(const T &v, T *dropped) { PushInternal(v, dropped); }

  void push(T &&v) {  // NOLINT(build/c++11)
    push(std::move(v), nullptr);
  }
  void push(T &&v, T *dropped) {  // NOLINT(build/c++11)
    PushInternal(std::move(v), dropped);
  }

  // Peeks the bottom result without calling Extract()
  const T &peek_bottom();

  // Extract the elements as a vector sorted in descending order
  std::vector<T> *Extract();

  // Return an iterator to the beginning (end) of the container,
  UnsortedIterator unsorted_begin() const { return elements_.begin(); }
  UnsortedIterator unsorted_end() const { return elements_.begin() + size(); }

  // This removes all elements.  If Extract() or ExtractUnsorted() have been
  // called, this will put it back in an empty but useable state.
  void Reset();

 private:
  template <typename U>
  void PushInternal(U &&v, T *dropped);

  std::vector<T> elements_;
  size_t limit_;  // Maximum number of elements to find
  Cmp cmp_;       // Greater-than comparison function
  State state_ = UNORDERED;
};

template <class T, class Cmp>
template <typename U>
void TopN<T, Cmp>::PushInternal(U &&v, T *dropped) {
  if (limit_ == 0) {
    if (dropped) *dropped = std::forward<U>(v);
    return;
  }
  if (state_ != HEAP_SORTED) {
    elements_.push_back(std::forward<U>(v));
    if (state_ == UNORDERED || cmp_(elements_.back(), elements_.front())) {
      // Easy case: we just pushed the new element back
    } else {
      using std::swap;
      swap(elements_.front(), elements_.back());
    }
    if (elements_.size() == limit_ + 1) {
      // Transition from unsorted vector to a heap.
      std::make_heap(elements_.begin(), elements_.end(), cmp_);
      if (dropped) *dropped = std::move(elements_.front());
      std::pop_heap(elements_.begin(), elements_.end(), cmp_);
      state_ = HEAP_SORTED;
    }
  } else {
    // Only insert the new element if it is greater than the least element.
    if (cmp_(v, elements_.front())) {
      // Store new element in the last slot of elements_.
      elements_.back() = std::forward<U>(v);
      // stp::pop_heap() swaps elements_.front() and elements_.back() and
      // rearranges elements from [elements_.begin(), elements_.end() - 1)
      std::pop_heap(elements_.begin(), elements_.end(), cmp_);
      if (dropped) *dropped = std::move(elements_.back());
    } else {
      if (dropped) *dropped = std::forward<U>(v);
    }
  }
}

template <class T, class Cmp>
const T &TopN<T, Cmp>::peek_bottom() {
  if (state_ == UNORDERED) {
    // We need to do a linear scan to find out the bottom element
    int min_candidate = 0;
    for (size_t i = 1; i < elements_.size(); ++i) {
      if (cmp_(elements_[min_candidate], elements_[i])) {
        min_candidate = i;
      }
    }
    // By swapping the element at position 0 and the minimal
    // element, we transition to the BOTTOM_KNOWN state
    if (min_candidate != 0) {
      using std::swap;
      swap(elements_[0], elements_[min_candidate]);
    }
    state_ = BOTTOM_KNOWN;
  }
  return elements_.front();
}

template <class T, class Cmp>
std::vector<T> *TopN<T, Cmp>::Extract() {
  auto out = new std::vector<T>;
  out->swap(elements_);
  if (state_ != HEAP_SORTED) {
    std::sort(out->begin(), out->end(), cmp_);
  } else {
    out->pop_back();
    std::sort_heap(out->begin(), out->end(), cmp_);
  }
  return out;
}

template <class T, class Cmp>
void TopN<T, Cmp>::Reset() {
  elements_.clear();
  state_ = UNORDERED;
}

struct EmptyBeamState {};

template <typename T>
struct BeamProbability {
  BeamProbability() : total(kLogZero<T>()), blank(kLogZero<T>()), label(kLogZero<T>()) {}
  void Reset() {
    total = kLogZero<T>();
    blank = kLogZero<T>();
    label = kLogZero<T>();
  }
  T total;
  T blank;
  T label;
};

template <class T, class CTCBeamState>
class BeamRoot;
template <class T, class CTCBeamState = EmptyBeamState>
struct BeamEntry {
  BeamEntry<T, CTCBeamState> *parent;
  int label;
  // All instances of child BeamEntry are owned by *beam_root.
  std::map<int, BeamEntry<T, CTCBeamState> *> children;
  BeamProbability<T> oldp;
  BeamProbability<T> newp;
  CTCBeamState state;

  // BeamRoot<CTCBeamState>::AddEntry() serves as the factory method.
  friend BeamEntry<T, CTCBeamState> *BeamRoot<T, CTCBeamState>::AddEntry(BeamEntry<T, CTCBeamState> *p, int l);
  inline bool Active() const { return newp.total != kLogZero<T>(); }
  std::vector<int> LabelSeq(bool merge_repeated) const {
    std::vector<int> labels;
    int prev_label = -1;
    const BeamEntry<T, CTCBeamState> *c = this;
    while (c->parent != nullptr) {  // Checking c->parent to skip root leaf.
      if (!merge_repeated || c->label != prev_label) {
        labels.push_back(c->label);
      }
      prev_label = c->label;
      c = c->parent;
    }
    std::reverse(labels.begin(), labels.end());
    return labels;
  }

  // Return the child at the given index, or construct a new one in-place if
  // none was found.
  BeamEntry<T, CTCBeamState> &GetChild(int ind) {
    auto entry = children.emplace(ind, nullptr);
    auto &child_entry = entry.first->second;
    // If this is a new child, populate the BeamEntry<CTCBeamState>*.
    if (entry.second) {
      child_entry = beam_root->AddEntry(this, ind);
    }
    return *child_entry;
  }

 private:
  // Constructor giving parent, label, and the beam_root.
  BeamEntry(BeamEntry *p, int l, BeamRoot<T, CTCBeamState> *beam_root) : parent(p), label(l), beam_root(beam_root) {}
  BeamRoot<T, CTCBeamState> *beam_root;
  BeamEntry(const BeamEntry &) = delete;
  void operator=(const BeamEntry &) = delete;
};

// BeamComparer is the default beam comparer provided in CTCBeamSearch.
template <class T, class CTCBeamState = EmptyBeamState>
class BeamComparer {
 public:
  virtual ~BeamComparer() {}
  virtual bool inline operator()(const BeamEntry<T, CTCBeamState> *a, const BeamEntry<T, CTCBeamState> *b) const {
    return a->newp.total > b->newp.total;
  }
};

// This class owns all instances of BeamEntry.  This is used to avoid recursive
// destructor call during destruction.
template <class T, class CTCBeamState = EmptyBeamState>
class BeamRoot {
 public:
  BeamRoot(BeamEntry<T, CTCBeamState> *p, int l) { root_entry_ = AddEntry(p, l); }
  BeamRoot(const BeamRoot &) = delete;
  BeamRoot &operator=(const BeamRoot &) = delete;

  BeamEntry<T, CTCBeamState> *AddEntry(BeamEntry<T, CTCBeamState> *p, int l) {
    auto *new_entry = new BeamEntry<T, CTCBeamState>(p, l, this);
    beam_entries_.emplace_back(new_entry);
    return new_entry;
  }
  BeamEntry<T, CTCBeamState> *RootEntry() const { return root_entry_; }

 private:
  BeamEntry<T, CTCBeamState> *root_entry_ = nullptr;
  std::vector<std::unique_ptr<BeamEntry<T, CTCBeamState>>> beam_entries_;
};

template <typename T, typename CTCBeamState = ctc::EmptyBeamState,
          typename CTCBeamComparer = ctc::BeamComparer<T, CTCBeamState>>
class CTCBeamSearchDecoder : public CTCDecoder<T> {
  typedef ctc::BeamEntry<T, CTCBeamState> BeamEntry;
  typedef ctc::BeamRoot<T, CTCBeamState> BeamRoot;
  typedef ctc::BeamProbability<T> BeamProbability;

 public:
  typedef typename ctc::BaseBeamScorer<T, CTCBeamState> DefaultBeamScorer;
  CTCBeamSearchDecoder(int num_classes, int beam_width, BaseBeamScorer<T, CTCBeamState> *scorer, int batch_size = 1,
                       bool merge_repeated = false)
      : CTCDecoder<T>(num_classes, batch_size, merge_repeated),
        beam_width_(beam_width),
        leaves_(beam_width),
        beam_scorer_(scorer) {
    Reset();
  }

  ~CTCBeamSearchDecoder() override {}

  // Calculate the next step of the beam search and update the internal state.
  template <typename Vector>
  void Step(const Vector &log_input_t);

  // Reset the beam search
  void Reset();

  template <typename Vector>
  void InnerCompute(const int max_classes, const Vector &raw_input, const T label_selection_input_min, BeamEntry *b,
                    T norm_offset);

  // Extract the top n paths at current time step
  uint32_t TopPaths(int n, std::vector<std::vector<int>> *paths, std::vector<T> *log_probs, bool merge_repeated) const;

 private:
  int beam_width_;
  TopN<BeamEntry *, CTCBeamComparer> leaves_;
  std::unique_ptr<BeamRoot> beam_root_;
  BaseBeamScorer<T, CTCBeamState> *beam_scorer_;
  CTCBeamSearchDecoder(const CTCBeamSearchDecoder &) = delete;
  void operator=(const CTCBeamSearchDecoder &) = delete;
};
}  // namespace ctc

class CTCBeamSearchDecoderCPUKernelMod : public NativeCpuKernelMod {
 public:
  CTCBeamSearchDecoderCPUKernelMod() = default;
  ~CTCBeamSearchDecoderCPUKernelMod() override = default;

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

  std::vector<KernelTensorPtr> GetOutputs() override { return outputs_; }

 protected:
  std::vector<KernelAttr> GetOpSupport() override;

 private:
  template <typename T>
  bool CTCBeamSearchDecoderDoCompute(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                     const std::vector<AddressPtr> &outputs);

  size_t output_num;
  int64_t beam_width{100};
  int64_t top_paths{1};
  bool merge_repeated{false};
  TypeId inputs_type{kTypeUnknown};
  TypeId sequence_type{kTypeUnknown};
  ShapeVector inputs_shape;
  ShapeVector sequence_shape;
  std::vector<KernelTensorPtr> outputs_{};
  std::vector<ShapeVector> outputs_shapes_;
};

}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_CTC_BEAM_SEARCH_DECODER_CPU_KERNEL_H_
