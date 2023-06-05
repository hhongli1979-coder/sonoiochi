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

class MS_CORE_API DeviceAddressFuture {
 public:
  DeviceAddressFuture(std::future<DeviceAddressFutureDataPtr> future) : future_(std::move(future)) {}
  ~DeviceAddressFuture();
  std::shared_ptr<DeviceAddressFutureData> Wait();

 private:
  std::future<DeviceAddressFutureDataPtr> future_;
  DeviceAddressFutureDataPtr future_data_{nullptr};
};
using DeviceAddressFuturePtr = std::shared_ptr<DeviceAddressFuture>;

class MS_CORE_API FutureTensor : public tensor::Tensor {
 public:
  FutureTensor(TypeId type, const ShapeVector& shape) : Tensor(type, shape) {}
  ~FutureTensor() override = default;
  void FutureGet() const override;
  void SetFuture(const std::shared_ptr<DeviceAddressFuture> &future);

 private:
  mutable DeviceAddressFuturePtr device_address_future_{nullptr};
};
}  // namespace pynative
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_INCLUDE_COMMON_UTILS_FUTURE_TENSOR_H_
