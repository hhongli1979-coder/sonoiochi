//
// Created by jojo on 23-6-5.
//

#ifndef MINDSPORE_MINDSPORE_CCSRC_INCLUDE_COMMON_UTILS_FUTURE_TENSOR_H_
#define MINDSPORE_MINDSPORE_CCSRC_INCLUDE_COMMON_UTILS_FUTURE_TENSOR_H_

#include "ir/tensor.h"

namespace mindspore {
namespace pynative {
using DeviceAddressFutureData = tensor::FutureData<DeviceSync>;
using DeviceAddressFutureDataPtr = std::shared_ptr<DeviceAddressFutureData>;

class MS_CORE_API DeviceAddressFuture : public tensor::FutureBase<DeviceSync> {
 public:
  DeviceAddressFuture(std::future<DeviceAddressFutureDataPtr> future)
      : tensor::FutureBase<DeviceSync>(std::move(future)) {}
  ~DeviceAddressFuture() override;
  std::shared_ptr<DeviceSync> Get() override;
};
using DeviceAddressFuturePtr = std::shared_ptr<DeviceAddressFuture>;
}  // namespace pynative
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_INCLUDE_COMMON_UTILS_FUTURE_TENSOR_H_
