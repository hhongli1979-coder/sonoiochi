//
// Created by jojo on 24-7-26.
//

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_ASYNC_DUMPER_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_ASYNC_DUMPER_H_

#include <utility>
#include <vector>
#include <memory>
#include <map>
#include <string>
#include <unordered_map>
#include <set>
#include "utils/ms_utils.h"
#include "runtime/hardware/device_context.h"
#include "include/backend/device_address.h"

namespace mindspore {
namespace pynative {
class BACKEND_EXPORT AsyncDumper {
 public:
  static AsyncDumper &Get();

  void Watch(const device::DeviceContext *device_context, size_t stream_id, const std::string &name);

  uint64_t Dump(const device::DeviceContext *device_context,
            size_t stream_id,
            const std::string &name,
            const std::vector<tensor::BaseTensorPtr> &tensors);

  void GetTensors(vector<tensor::BaseTensorPtr> *tensors, const tensor::BaseTensorPtr &tensor) {
    tensors->push_back(tensor);
  }

  template <class T>
  void GetTensors(vector<tensor::BaseTensorPtr> *tensors, const T &vale) {
    // skip
  }

  template <typename... T>
  void DumpAll(const device::DeviceContext *device_context,
                size_t stream_id,
                const std::string &name,
                const T &... args) {
    std::vector<tensor::BaseTensorPtr> tensors;
    (GetTensors(&tensors, args), ...);
    Dump(device_context, stream_id, name, tensors);
  }

  void DumpKernelTensors(const device::DeviceContext *device_context,
                        size_t stream_id,
                        const std::string &name,
                        const vector<device::KernelTensor *> &kts);

 private:
  AsyncDumper() = default;
  ~AsyncDumper() = default;
  DISABLE_COPY_AND_ASSIGN(AsyncDumper);
};
}
}
#endif //MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_ASYNC_DUMPER_H_
