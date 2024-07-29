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

  void Dump(const device::DeviceContext *device_context,
            size_t stream_id,
            uint64_t op_id,
            const std::string &name,
            const std::vector<tensor::BaseTensorPtr> &tensors);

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
