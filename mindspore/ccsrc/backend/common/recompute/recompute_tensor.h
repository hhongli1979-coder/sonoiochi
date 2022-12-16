//
// Created by z50021472 on 2022/4/26.
//

#ifndef MINDSPORE_RECOMPUTE_TENSOR_H
#define MINDSPORE_RECOMPUTE_TENSOR_H

#include <memory>
#include <set>

namespace mindspore {
namespace auto_recompute {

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
  kTensorToGrad,
  kUnknown
};

class ARTensor {
 public:

  lifetime_t lifetime_;
  TensorType type_;
  size_t aligned_size_{0};

  std::set<size_t> destination_nodes_;

  explicit ARTensor(size_t id, size_t source_node_id, size_t real_size)
  : id_(id), source_node_id_(source_node_id), original_size_(real_size) {
    const size_t alignment = 512;
    const size_t alignment_complement = 31;
    aligned_size_ = (real_size > 0) ? ((real_size + alignment + alignment_complement) / alignment) * alignment : 0;
  }
  ARTensor(const ARTensor& ) = delete;
  ARTensor &operator=(const ARTensor &) = delete;
  ~ARTensor() = default;

  size_t GetID() const { return id_; }
  size_t GetSourceNodeId() const { return source_node_id_; }
  size_t GetOriginalSize() const { return original_size_; }
  size_t GetAlignedSize() const { return aligned_size_; }

 private:

  const size_t id_{0}; //遍历生成的id
  const size_t source_node_id_{0};
  const size_t original_size_{0};
};

using ARTensorPtr = std::shared_ptr<ARTensor>;
}
}
#endif  // MINDSPORE_RECOMPUTE_TENSOR_H
