//
// Created by jojo on 24-8-28.
//

#include "mindspore/core/include/ir/refactor/op_reg.h"
#include "mindspore/ops/kernel/ascend/pyboost/refactor/add_op.h"
#include "runtime/hardware/device_context.h"
#include "runtime/hardware/device_context_manager.h"
#include "runtime/device/device_address_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "include/common/profiler.h"
#include "runtime/pynative/op_executor.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace ascend {
using MemBlock = kernel::pyboost::MemBlock;
tensor::MsTensor EmptyLike(const tensor::MsTensor &input) {
  return {std::make_unique<tensor::BaseTensor>(input.data_type(), input.shape())};
}

device::DeviceContext *GetDeviceContext() {
  auto device_id = MsContext::GetInstance()->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  auto device_context = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext({kAscendDevice, device_id});
  MS_EXCEPTION_IF_NULL(device_context);
  device_context->Initialize();

  MS_EXCEPTION_IF_NULL(device_context->device_res_manager_);
  (void)device_context->device_res_manager_->BindDeviceToCurrentThread(false);
  return device_context;
}

void MallocInput(const tensor::MsTensor &tensor) {
  static auto device_context = GetDeviceContext();
  runtime::DeviceAddressUtils::CreateInputTensorAddress(device_context, tensor.impl());
  runtime::DeviceAddressUtils::MallocForInput(device_context, tensor.impl());
}

void MallocOutput(const tensor::MsTensor &tensor) {
  static auto device_context = GetDeviceContext();
  runtime::DeviceAddressUtils::CreateOutputTensorAddress(device_context, tensor.impl());
  runtime::DeviceAddressUtils::MallocForOutput(device_context, tensor.impl());
}

/////////////////////////////////////////
////// Operator Detail Implemention /////
/////////////////////////////////////////

tensor::MsTensor AddCall(const tensor::MsTensor &self, const tensor::MsTensor &other) {
  auto out = EmptyLike(self);

  MallocInput(self);
  MallocInput(other);
  MallocOutput(out);

  static auto device_context = GetDeviceContext();
  ScalarPtr alpha = std::make_shared<Int64Imm>(1);
  // launch
  LAUNCH_ACLNN(aclnnAdd, device_context, kDefaultStreamIndex, self.impl(), other.impl(), alpha, out.impl());
  // auto grad.
  return out;
}

class RegOp {
 public:
  RegOp() {
    mindspore::ops::AddOp::RegCallFunc(ops::DispatchKey::kAscend, AddCall);
  }
};

static auto reg_op = RegOp();
}
}
}
