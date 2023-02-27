//
// Created by z50021472 on 2022/5/6.
//

#ifndef MINDSPORE_RECOMPUTE_PARAM_H
#define MINDSPORE_RECOMPUTE_PARAM_H

#include <memory>
#include <string>

namespace mindspore {
namespace auto_recompute {
class ARParam {
 public:
  ARParam(size_t id, const std::string &source_node_name, size_t index, const void* addr, size_t size)
    : id_(id), source_node_name_(source_node_name), output_index_(index),
      addr_(const_cast<void*>(addr)), size_(size) {}

  ~ARParam() = default;

  const size_t id_{0};
  std::string source_node_name_;
  size_t output_index_;
  void* addr_;
  size_t size_;
};

using ARParamPtr = std::shared_ptr<ARParam>;
}
}
#endif  // MINDSPORE_RECOMPUTE_PARAM_H
