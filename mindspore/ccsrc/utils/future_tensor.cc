//
// Created by jojo on 23-6-5.
//

#include "include/common/utils/future_tensor.h"
#include "pybind_api/gil_scoped_long_running.h"

namespace mindspore {
namespace pynative {
DeviceAddressFuture::~DeviceAddressFuture() {
  if (future_.valid()) {
    try {
      (void)future_.get();
    } catch (...) {
      MS_LOG(INFO) << "Find error and ignore when destroy future";
    }
  }
}
std::shared_ptr<DeviceSync> DeviceAddressFuture::Get() {
  if (future_.valid()) {
    GilReleaseWithCheck gil_release;
    auto future_data = future_.get();
    if (future_data->GetException() != nullptr) {
      std::rethrow_exception(future_data->GetException());
    }
    future_data_ = future_data;
  }
  if (future_data_ != nullptr) {
    return future_data_->GetData();
  } else {
    return nullptr;
  }
}
}  // namespace pynative
}  // namespace mindspore
