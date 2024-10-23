/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include <cstdint>
#include <thread>
#include <future>
#include "transform/acl_ir/op_api_util.h"
#include "runtime/pipeline/pipeline.h"
#include "runtime/pipeline/task/device_task.h"
#include "runtime/pynative/op_executor.h"
namespace mindspore {
namespace kernel {
namespace pyboost {
int8_t GetCubeMathType() { return transform::OpApiUtil::GetCubeMathType(); }

std::pair<int64_t, int64_t> UpdateGeneratorState(const tensor::BaseTensorPtr &seed, const tensor::BaseTensorPtr &offset,
                                                 int64_t step) {
  runtime::Pipeline::Get().WaitAll();
  auto seed_value = *static_cast<int64_t *>(seed->data_c());
  offset->set_device_address(nullptr);
  auto offset_ptr = static_cast<int64_t *>(offset->data_c());
  auto offset_value = *offset_ptr;
  *offset_ptr += step;
  return {seed_value, offset_value};
}

template <typename T>
std::vector<T> GetArrayTensorValue(const tensor::BaseTensorPtr &tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  if (tensor->device_address()) {
    tensor->data_sync();
  }
  auto element_size = tensor->DataSize();
  auto expect_byte_size = sizeof(T) * element_size;
  auto byte_size = tensor->Size();
  MS_EXCEPTION_IF_CHECK_FAIL((byte_size == expect_byte_size),
                             "The byte size in base tensor [" + std::to_string(byte_size) +
                               "] is not equal to the data type size * element_size [" +
                               std::to_string(expect_byte_size) + "]");
  std::vector<T> array_data;
  T *data = reinterpret_cast<T *>(tensor->data_c());
  array_data.assign(data, data + element_size);
  return array_data;
}

template std::vector<float16> GetArrayTensorValue(const tensor::BaseTensorPtr &tensor);
template std::vector<float> GetArrayTensorValue(const tensor::BaseTensorPtr &tensor);
template std::vector<double> GetArrayTensorValue(const tensor::BaseTensorPtr &tensor);
template std::vector<bfloat16> GetArrayTensorValue(const tensor::BaseTensorPtr &tensor);
template std::vector<int8_t> GetArrayTensorValue(const tensor::BaseTensorPtr &tensor);
template std::vector<int16_t> GetArrayTensorValue(const tensor::BaseTensorPtr &tensor);
template std::vector<int32_t> GetArrayTensorValue(const tensor::BaseTensorPtr &tensor);
template std::vector<int64_t> GetArrayTensorValue(const tensor::BaseTensorPtr &tensor);
template std::vector<uint8_t> GetArrayTensorValue(const tensor::BaseTensorPtr &tensor);
template std::vector<bool> GetArrayTensorValue(const tensor::BaseTensorPtr &tensor);

template <typename T>
T GetScalarTensorValue(const tensor::BaseTensorPtr &tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  if (tensor->device_address()) {
    tensor->data_sync();
  }
  const auto &shape = tensor->shape();
  if (!shape.empty()) {
    MS_LOG(EXCEPTION) << "The src tensor should be scalar tensor with empty shape, but got tensor's shape " << shape;
  }
  size_t byte_size = tensor->Size();
  MS_EXCEPTION_IF_CHECK_FAIL((byte_size == sizeof(T)),
                             "The byte size in base tensor which contains a scalar [" + std::to_string(byte_size) +
                               "] is not equal to the data type size [" + std::to_string(sizeof(T)) + "]");
  T *data = reinterpret_cast<T *>(tensor->data_c());
  return *data;
}

template bool GetScalarTensorValue(const tensor::BaseTensorPtr &tensor);
template int8_t GetScalarTensorValue(const tensor::BaseTensorPtr &tensor);
template int16_t GetScalarTensorValue(const tensor::BaseTensorPtr &tensor);
template int32_t GetScalarTensorValue(const tensor::BaseTensorPtr &tensor);
template int64_t GetScalarTensorValue(const tensor::BaseTensorPtr &tensor);
template uint8_t GetScalarTensorValue(const tensor::BaseTensorPtr &tensor);
template float16 GetScalarTensorValue(const tensor::BaseTensorPtr &tensor);
template float GetScalarTensorValue(const tensor::BaseTensorPtr &tensor);
template double GetScalarTensorValue(const tensor::BaseTensorPtr &tensor);
template bfloat16 GetScalarTensorValue(const tensor::BaseTensorPtr &tensor);

ScalarPtr MakeScalar(const tensor::BaseTensorPtr &tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  auto type_id = tensor->data_type();
  ScalarPtr scalar_ptr{nullptr};
  switch (type_id) {
    case kNumberTypeBool:
      scalar_ptr = std::make_shared<BoolImm>(GetScalarTensorValue<bool>(tensor));
      break;
    case kNumberTypeInt8:
      scalar_ptr = std::make_shared<Int8Imm>(GetScalarTensorValue<int8_t>(tensor));
      break;
    case kNumberTypeInt16:
      scalar_ptr = std::make_shared<Int16Imm>(GetScalarTensorValue<int16_t>(tensor));
      break;
    case kNumberTypeInt:
    case kNumberTypeInt32:
      scalar_ptr = std::make_shared<Int32Imm>(GetScalarTensorValue<int32_t>(tensor));
      break;
    case kNumberTypeInt64:
      scalar_ptr = std::make_shared<Int64Imm>(GetScalarTensorValue<int64_t>(tensor));
      break;
    case kNumberTypeUInt8:
      scalar_ptr = std::make_shared<UInt8Imm>(GetScalarTensorValue<uint8_t>(tensor));
      break;
    case kNumberTypeFloat16:
      scalar_ptr = std::make_shared<FP32Imm>(static_cast<float>(GetScalarTensorValue<float16>(tensor)));
      break;
    case kNumberTypeFloat:
    case kNumberTypeFloat32:
      scalar_ptr = std::make_shared<FP32Imm>(GetScalarTensorValue<float>(tensor));
      break;
    case kNumberTypeFloat64:
    case kNumberTypeDouble:
      scalar_ptr = std::make_shared<FP64Imm>(GetScalarTensorValue<double>(tensor));
      break;
    case kNumberTypeBFloat16:
      scalar_ptr = std::make_shared<BF16Imm>(GetScalarTensorValue<bfloat16>(tensor));
      break;
    default:
      MS_LOG(EXCEPTION) << "Not support type_id " << TypeIdToString(type_id);
  }
  return scalar_ptr;
}

template <typename T>
ScalarPtr MakeScalar(T num, TypeId type_id) {
  ScalarPtr scalar_ptr{nullptr};
  switch (type_id) {
    case kNumberTypeBool:
      scalar_ptr = std::make_shared<BoolImm>(static_cast<bool>(num));
      break;
    case kNumberTypeInt8:
      scalar_ptr = std::make_shared<Int8Imm>(static_cast<int8_t>(num));
      break;
    case kNumberTypeInt16:
      scalar_ptr = std::make_shared<Int16Imm>(static_cast<int16_t>(num));
      break;
    case kNumberTypeInt:
    case kNumberTypeInt32:
      scalar_ptr = std::make_shared<Int32Imm>(static_cast<int32_t>(num));
      break;
    case kNumberTypeInt64:
      scalar_ptr = std::make_shared<Int64Imm>(static_cast<int64_t>(num));
      break;
    case kNumberTypeUInt8:
      scalar_ptr = std::make_shared<UInt8Imm>(static_cast<uint8_t>(num));
      break;
    case kNumberTypeFloat16:
      scalar_ptr = std::make_shared<FP32Imm>(static_cast<float>(num));
      break;
    case kNumberTypeFloat:
    case kNumberTypeFloat32:
      scalar_ptr = std::make_shared<FP32Imm>(static_cast<float>(num));
      break;
    case kNumberTypeFloat64:
    case kNumberTypeDouble:
      scalar_ptr = std::make_shared<FP64Imm>(static_cast<double>(num));
      break;
    case kNumberTypeBFloat16:
      scalar_ptr = std::make_shared<BF16Imm>(static_cast<bfloat16>(num));
      break;
    default:
      MS_LOG(EXCEPTION) << "Not support type_id " << TypeIdToString(type_id);
  }
  return scalar_ptr;
}

template ScalarPtr MakeScalar(bool num, TypeId type_id);
template ScalarPtr MakeScalar(int8_t num, TypeId type_id);
template ScalarPtr MakeScalar(int16_t num, TypeId type_id);
template ScalarPtr MakeScalar(int32_t num, TypeId type_id);
template ScalarPtr MakeScalar(int64_t num, TypeId type_id);
template ScalarPtr MakeScalar(uint8_t num, TypeId type_id);
template ScalarPtr MakeScalar(float16 num, TypeId type_id);
template ScalarPtr MakeScalar(float num, TypeId type_id);
template ScalarPtr MakeScalar(double num, TypeId type_id);
template ScalarPtr MakeScalar(bfloat16 num, TypeId type_id);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
