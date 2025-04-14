//
// Created by jojo on 25-4-14.
//

#include "mindspore/ops/kernel/cpu/pyboost/customize/clone.h"
#include "mindspore/ccsrc/pyboost/customize/op_common.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

tensor::BaseTensorPtr CloneCPUCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor) {
  MS_LOG(DEBUG) << "Clone Call start";
  OpRunner::InferOpOutput(op, input_tensor);

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor]() {
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(device_context, input_tensor);
    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(device_context, outputs);

    // Inplace output need be front
    memcpy(outputs[0]->device_address()->GetMutablePtr(), input_tensor->device_address()->GetMutablePtr(),
                      input_tensor->data().nbytes());
    MS_LOG(DEBUG) << "Clone Launch end";
  }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore