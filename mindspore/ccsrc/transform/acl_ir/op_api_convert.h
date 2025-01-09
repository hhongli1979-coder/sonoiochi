/**
 * Copyright 2023-2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_TRANSFORM_ACL_IR_OP_API_CONVERT_H_
#define MINDSPORE_CCSRC_TRANSFORM_ACL_IR_OP_API_CONVERT_H_

#include <dlfcn.h>
#include <vector>
#include <string>
#include <memory>
#include <algorithm>
#include <functional>
#include <regex>
#include <utility>
#include <tuple>
#include "acl/acl_base.h"
#include "ir/tensor.h"
#include "transform/acl_ir/acl_convert.h"
#include "plugin/device/ascend/hal/common/ascend_utils.h"
#include "plugin/device/ascend/hal/device/ascend_device_address.h"
#include "transform/acl_ir/acl_helper.h"
#include "runtime/device/ms_device_shape_transfer.h"
#include "transform/acl_ir/op_api_lib.h"
#include "transform/acl_ir/convert_utils.h"
#include "transform/acl_ir/convert_type/convert_type_inner.h"
#include "transform/acl_ir/convert_type/convert_types.h"

namespace mindspore::transform {

inline std::vector<void *> GetAddr(const std::vector<KernelTensor *> tensor_list) {
  std::vector<void *> addr_list;
  for (const auto &tensor : tensor_list) {
    MS_EXCEPTION_IF_NULL(tensor);
    (void)addr_list.emplace_back(tensor->device_ptr());
  }
  return addr_list;
}

inline std::vector<void *> GetAddr(KernelTensor *tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  if (tensor->tensor_storage_info() && tensor->tensor_storage_info()->is_contiguous) {
    auto offset = tensor->tensor_storage_info()->storage_offset;
    auto type_size = GetTypeByte(TypeIdToType(tensor->dtype_id()));
    return {reinterpret_cast<void *>(reinterpret_cast<uint8_t *>(tensor->device_ptr()) + offset * type_size)};
  }
  return {tensor->device_ptr()};
}

inline std::vector<void *> GetAddr(const std::pair<KernelTensor *, bool> &tensor_pair) {
  MS_EXCEPTION_IF_NULL(tensor_pair.first);
  if (tensor_pair.first->tensor_storage_info() && tensor_pair.first->tensor_storage_info()->is_contiguous) {
    auto offset = tensor_pair.first->tensor_storage_info()->storage_offset;
    auto type_size = GetTypeByte(TypeIdToType(tensor_pair.first->dtype_id()));
    return {
      reinterpret_cast<void *>(reinterpret_cast<uint8_t *>(tensor_pair.first->device_ptr()) + offset * type_size)};
  }
  return {tensor_pair.first->device_ptr()};
}

inline std::vector<void *> GetAddr(const std::vector<tensor::BaseTensorPtr> &tensor_list) {
  std::vector<void *> addr_list;
  for (const auto &tensor : tensor_list) {
    MS_EXCEPTION_IF_NULL(tensor);
    (void)addr_list.emplace_back(tensor->device_address()->GetMutablePtr());
  }
  return addr_list;
}

inline std::vector<void *> GetAddr(const tensor::BaseTensorPtr &tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  return {tensor->device_address()->GetMutablePtr()};
}

inline std::vector<void *> GetAddr(const device::DeviceAddressPtr &device_address) {
  return {device_address->GetMutablePtr()};
}

inline std::vector<void *> GetAddr(const std::pair<tensor::BaseTensorPtr, bool> &tensor_pair) {
  MS_EXCEPTION_IF_NULL(tensor_pair.first);
  return {tensor_pair.first->device_address()->GetMutablePtr()};
}

inline std::vector<void *> GetAddr(const std::optional<tensor::BaseTensorPtr> &tensor) {
  if (tensor.has_value()) {
    return {tensor.value()->device_address()->GetMutablePtr()};
  }
  return {nullptr};
}

inline std::vector<void *> GetAddr(const std::vector<tensor::TensorPtr> &tensor_list) {
  std::vector<void *> addr_list;
  for (const auto &tensor : tensor_list) {
    MS_EXCEPTION_IF_NULL(tensor);
    (void)addr_list.emplace_back(tensor->device_address()->GetMutablePtr());
  }
  return addr_list;
}

inline std::vector<void *> GetAddr(const tensor::TensorPtr &tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  return {tensor->device_address()->GetMutablePtr()};
}

inline std::vector<void *> GetAddr(const std::pair<tensor::TensorPtr, bool> &tensor_pair) {
  MS_EXCEPTION_IF_NULL(tensor_pair.first);
  return {tensor_pair.first->device_address()->GetMutablePtr()};
}

inline std::vector<void *> GetAddr(const std::optional<tensor::TensorPtr> &tensor) {
  if (tensor.has_value()) {
    return {tensor.value()->device_address()->GetMutablePtr()};
  }
  return {nullptr};
}

inline std::vector<void *> GetAddr(const std::pair<std::vector<int64_t>, bool> &int_array_input) {
  if (int_array_input.second) {
    return {nullptr};
  }
  return {};
}

template <typename T>
inline std::vector<void *> GetAddr(T) {
  return {};
}

inline void FillAddress(std::vector<std::vector<void *>> *) {}

template <typename T, typename... Ts>
inline void FillAddress(std::vector<std::vector<void *>> *address_list, const T &arg, const Ts &... args) {
  // Current only input/output support nullptr.
  if constexpr (std::is_same_v<T, std::nullptr_t>) {
    std::vector<void *> empty_addr = {nullptr};
    (void)address_list->emplace_back(std::move(empty_addr));
  } else {
    (void)address_list->emplace_back(GetAddr(arg));
  }
  FillAddress(address_list, args...);
}

template <typename... Ts>
inline std::vector<std::vector<void *>> GetTensorAddress(const Ts &... args) {
  std::vector<std::vector<void *>> address_list;
  FillAddress(&address_list, args...);
  return address_list;
}

template <typename T>
T ConvertKernelTensor(mindspore::kernel::KernelTensor *tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  return tensor->GetValueWithCheck<T>();
}

template <>
inline ScalarPtr ConvertKernelTensor<ScalarPtr>(mindspore::kernel::KernelTensor *tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  if (tensor->dtype_id() == kMetaTypeNone) {
    // for None
    return nullptr;
  }
  auto value_ptr = tensor->GetValueTrack();
  if (value_ptr == nullptr || !value_ptr->isa<Scalar>()) {
    if (tensor->dtype_id() == kNumberTypeBool) {
      auto value = tensor->GetValueWithCheck<bool>();
      value_ptr = std::make_shared<BoolImm>(value);
    } else if (tensor->dtype_id() == kNumberTypeInt64) {
      auto value = tensor->GetValueWithCheck<int64_t>();
      value_ptr = std::make_shared<Int64Imm>(value);
    } else if (tensor->dtype_id() == kNumberTypeDouble || tensor->dtype_id() == kNumberTypeFloat64) {
      auto value = tensor->GetValueWithCheck<double>();
      value_ptr = std::make_shared<FP64Imm>(value);
    } else if (tensor->dtype_id() == kNumberTypeFloat32) {
      auto value = tensor->GetValueWithCheck<float>();
      value_ptr = std::make_shared<FP32Imm>(value);
    } else if (tensor->dtype_id() == kNumberTypeInt32) {
      auto value = tensor->GetValueWithCheck<int32_t>();
      value_ptr = std::make_shared<Int32Imm>(value);
    } else if (tensor->dtype_id() == kNumberTypeInt8) {
      auto value = tensor->GetValueWithCheck<int8_t>();
      value_ptr = std::make_shared<Int8Imm>(value);
    } else if (tensor->dtype_id() == kNumberTypeInt16) {
      auto value = tensor->GetValueWithCheck<int16_t>();
      value_ptr = std::make_shared<Int16Imm>(value);
    } else if (tensor->dtype_id() == kNumberTypeUInt8) {
      auto value = tensor->GetValueWithCheck<uint8_t>();
      value_ptr = std::make_shared<UInt8Imm>(value);
    } else if (tensor->dtype_id() == kNumberTypeBFloat16) {
      auto value = tensor->GetValueWithCheck<bfloat16>();
      value_ptr = std::make_shared<BF16Imm>(value);
    } else {
      MS_LOG(EXCEPTION) << "Currently not support value type: " << tensor->dtype_id();
    }
  }

  MS_EXCEPTION_IF_NULL(value_ptr);
  auto scalar_ptr = value_ptr->cast<ScalarPtr>();
  MS_EXCEPTION_IF_NULL(scalar_ptr);
  return scalar_ptr;
}

template <>
inline std::vector<int64_t> ConvertKernelTensor<std::vector<int64_t>>(mindspore::kernel::KernelTensor *tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  auto res = tensor->GetOptionalValueWithCheck<std::vector<int64_t>>();
  if (res.has_value()) {
    return res.value();
  }
  return {};
}

template <>
inline std::vector<float> ConvertKernelTensor<std::vector<float>>(mindspore::kernel::KernelTensor *tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  return tensor->GetValueWithCheck<std::vector<float>>();
}

template <>
inline std::vector<uint8_t> ConvertKernelTensor<std::vector<uint8_t>>(mindspore::kernel::KernelTensor *tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  return tensor->GetValueWithCheck<std::vector<uint8_t>>();
}

template <>
inline TypeId ConvertKernelTensor<TypeId>(mindspore::kernel::KernelTensor *tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  return tensor->dtype_id();
}

template <>
inline std::vector<mindspore::kernel::KernelTensorPtr>
ConvertKernelTensor<std::vector<mindspore::kernel::KernelTensorPtr>>(mindspore::kernel::KernelTensor *tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  if (tensor->type_id() != kObjectTypeTuple && tensor->type_id() != kObjectTypeList) {
    return {std::make_shared<mindspore::kernel::KernelTensor>(*tensor)};
  }
  auto shape = tensor->GetShapeVector();
  if (shape.empty()) {
    MS_LOG(EXCEPTION) << "Current tensor is a tuple of tensor, but get a empty shape!";
  }
  if (shape[kIndex0] <= 0) {
    MS_LOG(EXCEPTION) << shape << " is an invalid shape, please check op infer!";
  }

  std::vector<mindspore::kernel::KernelTensorPtr> res;

  auto split_num = shape[kIndex0];
  auto offset = tensor->size() / split_num;
  auto new_shape = shape;
  new_shape.erase(new_shape.begin());

  for (int i = 0; i < split_num; ++i) {
    auto new_tensor = std::make_shared<mindspore::kernel::KernelTensor>(*tensor);
    new_tensor->SetType(std::make_shared<TensorType>(TypeIdToType(tensor->dtype_id())));
    auto tensor_shape = std::make_shared<abstract::TensorShape>();
    tensor_shape->SetShapeVector(new_shape);
    new_tensor->SetShape(tensor_shape);
    new_tensor->set_device_ptr(
      reinterpret_cast<void *>(reinterpret_cast<uint8_t *>(tensor->device_ptr()) + offset * i));
    new_tensor->set_size(offset);
    (void)res.emplace_back(new_tensor);
  }
  return res;
}

inline void Release(aclTensor *p) {
  static const auto aclDestroyTensor = GET_OP_API_FUNC(aclDestroyTensor);
  if (aclDestroyTensor == nullptr) {
    return;
  }
  aclDestroyTensor(p);
}

inline void Release(aclScalar *p) {
  static const auto aclDestroyScalar = GET_OP_API_FUNC(aclDestroyScalar);
  if (aclDestroyScalar == nullptr) {
    return;
  }
  aclDestroyScalar(p);
}

inline void Release(aclIntArray *p) {
  static const auto aclDestroyIntArray = GET_OP_API_FUNC(aclDestroyIntArray);
  if (aclDestroyIntArray == nullptr) {
    return;
  }

  aclDestroyIntArray(p);
}

inline void Release(aclBoolArray *p) {
  static const auto aclDestroyBoolArray = GET_OP_API_FUNC(aclDestroyBoolArray);
  if (aclDestroyBoolArray == nullptr) {
    return;
  }

  aclDestroyBoolArray(p);
}

inline void Release(aclFloatArray *p) {
  static const auto aclDestroyFloatArray = GET_OP_API_FUNC(aclDestroyFloatArray);
  if (aclDestroyFloatArray == nullptr) {
    return;
  }

  aclDestroyFloatArray(p);
}

inline void Release(aclTensorList *p) {
  static const auto aclDestroyTensorList = GET_OP_API_FUNC(aclDestroyTensorList);
  if (aclDestroyTensorList == nullptr) {
    return;
  }

  aclDestroyTensorList(p);
}

template <typename T>
void Release(T value) {
  (void)value;
}

template <typename Tuple, size_t... I>
void CallRelease(Tuple t, std::index_sequence<I...>) {
  (void)std::initializer_list<int>{(Release(std::get<I>(t)), 0)...};
}

template <typename Tuple>
void ReleaseConvertTypes(const Tuple &t) {
  static constexpr auto size = std::tuple_size<Tuple>::value;
  CallRelease(t, std::make_index_sequence<size>{});
}

inline ShapeVector UpdateOutputShape(const aclTensor *tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  static const auto op_api_func = GetOpApiFunc("aclGetViewShape");
  if (op_api_func == nullptr) {
    MS_LOG(EXCEPTION) << "aclGetViewShape not in " << GetOpApiLibName() << ", please check!";
  }
  using aclGetViewShapeFunc = int (*)(const aclTensor *tensor, int64_t **view_dims, uint64_t *view_dims_num);
  auto aclGetViewShape = reinterpret_cast<aclGetViewShapeFunc>(op_api_func);
  int64_t *view_dims = nullptr;
  uint64_t view_dim_num = 0;
  auto ret = aclGetViewShape(tensor, &view_dims, &view_dim_num);
  if (ret != 0) {
    MS_LOG(EXCEPTION) << "aclGetViewShape failed!";
  }
  ShapeVector output_shape(view_dims, view_dims + view_dim_num);
  delete view_dims;
  view_dims = nullptr;
  return output_shape;
}

inline void GetShape(aclTensor *tensor, std::vector<ShapeVector> *shape_list) {
  shape_list->emplace_back(UpdateOutputShape(tensor));
}

template <typename T>
void GetShape(T param, std::vector<ShapeVector> *shape_list) {
  shape_list->emplace_back(ShapeVector());
}

template <typename Tuple, size_t... I>
void CallFillShape(std::vector<ShapeVector> *shape_list, Tuple t, std::index_sequence<I...>) {
  (void)std::initializer_list<int>{(GetShape(std::get<I>(t), shape_list), 0)...};
}

template <typename Tuple>
std::vector<ShapeVector> FillShapeListFromTuple(const Tuple &t) {
  static constexpr auto size = std::tuple_size<Tuple>::value;
  std::vector<ShapeVector> shape_list;
  CallFillShape(&shape_list, t, std::make_index_sequence<size>{});
  return shape_list;
}

inline void UpdateAddress(aclOpExecutor *executor, aclTensor *tensor, const std::vector<void *> &address, size_t *idx) {
  MS_EXCEPTION_IF_NULL(executor);
  static const auto aclSetTensorAddr = GET_OP_API_FUNC(aclSetTensorAddr);
  if (aclSetTensorAddr == nullptr) {
    MS_LOG(EXCEPTION) << "aclSetTensorAddr is nullptr";
    return;
  }

  if (address.size() < 1) {
    MS_LOG(DEBUG) << "UpdateAddress when address list size is: " << address.size();
    return;
  }
  if (address[0] == nullptr) {
    MS_LOG(DEBUG) << "Optional input's address of index " << idx;
    (*idx)++;
    return;
  }
  aclSetTensorAddr(executor, *idx, tensor, address[0]);
  MS_LOG(DEBUG) << "aclSetTensorAddr, idx " << *idx << " address " << address[0];
  (*idx)++;
}

inline void UpdateAddress(aclOpExecutor *executor, aclTensorList *tensors, const std::vector<void *> &address,
                          size_t *idx) {
  MS_EXCEPTION_IF_NULL(executor);
  MS_EXCEPTION_IF_NULL(tensors);
  static const auto aclSetDynamicTensorAddr = GET_OP_API_FUNC(aclSetDynamicTensorAddr);
  if (aclSetDynamicTensorAddr == nullptr) {
    MS_LOG(EXCEPTION) << "aclSetDynamicTensorAddr is nullptr";
    return;
  }
  for (size_t i = 0; i < address.size(); ++i) {
    aclSetDynamicTensorAddr(executor, *idx, i, tensors, address[i]);
    MS_LOG(DEBUG) << "aclSetDynamicTensorAddr, idx " << *idx << ", i " << i << " address " << address[i];
  }
  (*idx)++;
}

template <typename T>
inline void UpdateAddress(aclOpExecutor *, T, const std::vector<void *> &c, size_t *idx) {
  if (!c.empty()) {
    MS_LOG(DEBUG) << "UpdateAddress, optional tensor idx: " << *idx;
    (*idx)++;
  }
}

template <typename Tuple, size_t... I>
void CallUpdate(aclOpExecutor *executor, const std::vector<std::vector<void *>> &address_list, Tuple t,
                std::index_sequence<I...>) {
  size_t valid_index = 0;
  (void)std::initializer_list<int>{(UpdateAddress(executor, std::get<I>(t), address_list[I], &valid_index), 0)...};
}

template <typename Tuple>
void UpdateAddressForTensor(aclOpExecutor *executor, const std::vector<std::vector<void *>> &address_list,
                            const Tuple &t) {
  static constexpr auto size = std::tuple_size<Tuple>::value - kIndex2;
  CallUpdate(executor, address_list, t, std::make_index_sequence<size>{});
}

// return a Scalar with the input type
#define MAKE_SCALAR(num, typeid, out)                                       \
  switch (typeid) {                                                         \
    case kNumberTypeFloat32: {                                              \
      out = std::make_shared<FP32Imm>(static_cast<float>(num));             \
      break;                                                                \
    }                                                                       \
    case kNumberTypeFloat16: {                                              \
      out = std::make_shared<FP32Imm>(static_cast<float>(num));             \
      break;                                                                \
    }                                                                       \
    case kNumberTypeFloat64: {                                              \
      out = std::make_shared<FP64Imm>(static_cast<double>(num));            \
      break;                                                                \
    }                                                                       \
    case kNumberTypeInt8: {                                                 \
      out = std::make_shared<Int8Imm>(static_cast<int8_t>(num));            \
      break;                                                                \
    }                                                                       \
    case kNumberTypeInt16: {                                                \
      out = std::make_shared<Int16Imm>(static_cast<int16_t>(num));          \
      break;                                                                \
    }                                                                       \
    case kNumberTypeInt32: {                                                \
      out = std::make_shared<Int32Imm>(static_cast<int>(num));              \
      break;                                                                \
    }                                                                       \
    case kNumberTypeInt64: {                                                \
      out = std::make_shared<Int64Imm>(static_cast<int64_t>(num));          \
      break;                                                                \
    }                                                                       \
    case kNumberTypeBool: {                                                 \
      out = std::make_shared<BoolImm>(static_cast<bool>(num));              \
      break;                                                                \
    }                                                                       \
    case kNumberTypeUInt8: {                                                \
      out = std::make_shared<UInt8Imm>(static_cast<uint8_t>(num));          \
      break;                                                                \
    }                                                                       \
    case kNumberTypeBFloat16: {                                             \
      out = std::make_shared<BF16Imm>(static_cast<bfloat16>(num));          \
      break;                                                                \
    }                                                                       \
    default: {                                                              \
      MS_LOG(EXCEPTION) << "Not support typeid " << TypeIdToString(typeid); \
    }                                                                       \
  }

}  // namespace mindspore::transform
#endif  // MINDSPORE_CCSRC_TRANSFORM_ACL_IR_OP_API_CONVERT_H_
