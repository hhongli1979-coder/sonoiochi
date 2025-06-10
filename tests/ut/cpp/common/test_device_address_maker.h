/**
 * Copyright 2025 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef TESTS_UT_CPP_COMMON_TEST_DEVICE_ADDRESS_MAKER_H
#define TESTS_UT_CPP_COMMON_TEST_DEVICE_ADDRESS_MAKER_H

#include "common/common_test.h"
#include "ir/device_address_maker.h"
#include "tests/ut/cpp/common/device_common_test.h"

namespace mindspore {
namespace runtime {
namespace test {
DeviceSyncPtr MakeTestDeviceAddress(TypeId data_type, const ShapeVector &shape, void *data_ptr,
                                    DeviceAddressDeleter &&deleter) {
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  auto device_id = context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  auto data_size = SizeOf(shape) * abstract::TypeIdSize(data_type);
  auto device_context = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext({"CPU", device_id});
  MS_EXCEPTION_IF_NULL(device_context);
  MS_EXCEPTION_IF_NULL(device_context->device_res_manager_);
  auto device_address = device_context->device_res_manager_->CreateDeviceAddress(
    data_ptr, data_size, shape, Format::DEFAULT_FORMAT, data_type, "CPU", device_id, 0);
  device_address->SetPointerRefCountDeleter(std::move(deleter));
  return device_address;
}
}  // namespace test
}  // namespace runtime
}  // namespace mindspore
#endif  // TESTS_UT_CPP_COMMON_TEST_DEVICE_ADDRESS_MAKER_H
