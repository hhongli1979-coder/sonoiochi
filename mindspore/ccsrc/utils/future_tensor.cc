//
// Created by jojo on 23-6-5.
//

#include "include/common/utils/future_tensor.h"

namespace mindspore {
namespace pynative {
DeviceAddressFuture::~DeviceAddressFuture() {
  if (future_.valid()) {
    (void)future_.get();
  }
}

std::shared_ptr<DeviceAddressFutureData> DeviceAddressFuture::Wait() {
  if (future_.valid()) {
    auto future_data = future_.get();
    if (future_data->GetException() != nullptr) {
      std::rethrow_exception(future_data->GetException());
    }
    future_data_ = future_data;
  }
  return future_data_;
}

void FutureTensor::FutureGet() const {
  if (device_address_future_ != nullptr) {
    auto future_data = device_address_future_->Wait();
    device_sync_ = future_data->GetData();
    device_address_future_ = nullptr;
  }
}

void FutureTensor::SetFuture(const std::shared_ptr<DeviceAddressFuture> &future) {
  device_address_future_ = future;
}
}  // namespace pynative
}  // namespace mindspore

