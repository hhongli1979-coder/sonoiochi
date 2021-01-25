//
// Created by jojo on 1/23/21.
//

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_DATA_PARALLEL_BUCKET_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_DATA_PARALLEL_BUCKET_H_

#include <vector>
#include "ir/anf.h"
#include "runtime/device/device_address.h"
#include "backend/session/kernel_graph.h"

namespace mindspore::device {
class Bucket {
 public:
  Bucket() = default;
  ~Bucket() = default;

  // nodes need to do AllReduce
  void Init(const NotNull<KernelGraphPtr> &graph, void *stream, void *event);
  void Release();

 private:
  void DoAllReduce();
  void AllocateAllReduceAddr();
  std::vector<const DeviceAddress *> copy_address_list_;
  DeviceAddressPtr allreduce_addr{nullptr};
  void *stream_{nullptr};
  void *event_{nullptr};
};
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_DATA_PARALLEL_BUCKET_H_
