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

#include "transform/acl_ir/acl_convert.h"
#include "include/common/utils/convert_utils.h"

#include <map>
#include <algorithm>
#include "transform/acl_ir/acl_adapter_info.h"

namespace mindspore {
namespace transform {
namespace {
#define AT_ALL_MINDSPORE_TYPE_AND_ACL_DATATYPE_PAIR(_) \
  _(kNumberTypeBool, ACL_BOOL)                         \
  _(kNumberTypeInt, ACL_INT32)                         \
  _(kNumberTypeInt8, ACL_INT8)                         \
  _(kNumberTypeInt16, ACL_INT16)                       \
  _(kNumberTypeInt32, ACL_INT32)                       \
  _(kNumberTypeInt64, ACL_INT64)                       \
  _(kNumberTypeUInt, ACL_UINT32)                       \
  _(kNumberTypeUInt8, ACL_UINT8)                       \
  _(kNumberTypeUInt16, ACL_UINT16)                     \
  _(kNumberTypeUInt32, ACL_UINT32)                     \
  _(kNumberTypeUInt64, ACL_UINT64)                     \
  _(kNumberTypeFloat, ACL_FLOAT)                       \
  _(kNumberTypeFloat16, ACL_FLOAT16)                   \
  _(kNumberTypeFloat32, ACL_FLOAT)                     \
  _(kNumberTypeFloat64, ACL_DOUBLE)                    \
  _(kNumberTypeDouble, ACL_DOUBLE)                     \
  _(kNumberTypeComplex, ACL_DT_UNDEFINED)              \
  _(kNumberTypeComplex64, ACL_COMPLEX64)               \
  _(kNumberTypeComplex128, ACL_COMPLEX128)             \
  _(kNumberTypeInt4, ACL_DT_UNDEFINED)                 \
  _(kNumberTypeGLUInt, ACL_DT_UNDEFINED)

static const std::map<std::string, aclFormat> kMsFormatToAclFormat = {{kOpFormat_NCHW, ACL_FORMAT_NCHW},
                                                                      {kOpFormat_NHWC, ACL_FORMAT_NHWC},
                                                                      {kOpFormat_ND, ACL_FORMAT_ND},
                                                                      {kOpFormat_DEFAULT, ACL_FORMAT_ND},
                                                                      {kOpFormat_NC1HWC0, ACL_FORMAT_NC1HWC0}};

std::string aclDatatypeToStr(aclDataType type) {
  switch (type) {
    case ACL_FLOAT:
      return "float";
    case ACL_FLOAT16:
      return "float16";
    case ACL_INT8:
      return "int8";
    case ACL_INT32:
      return "int32";
    case ACL_UINT8:
      return "uint8";
    case ACL_INT16:
      return "int16";
    case ACL_UINT16:
      return "uint16";
    case ACL_UINT32:
      return "uint32";
    case ACL_INT64:
      return "int64";
    case ACL_UINT64:
      return "uint64";
    case ACL_DOUBLE:
      return "double";
    case ACL_BOOL:
      return "bool";
    case ACL_STRING:
      return "string";
    case ACL_COMPLEX64:
      return "complex64";
    case ACL_COMPLEX128:
      return "complex128";
    case ACL_BF16:
      return "bf16";
    default:
      return "undefined";
  }
}

std::string aclFormatToStr(aclFormat fmt) {
  switch (fmt) {
    case ACL_FORMAT_NCHW:
      return "NCHW";
    case ACL_FORMAT_NHWC:
      return "NHWC";
    case ACL_FORMAT_ND:
      return "ND";
    case ACL_FORMAT_NC1HWC0:
      return "NC1HWC0";
    case ACL_FORMAT_FRACTAL_Z:
      return "FRACTAL_Z";
    case ACL_FORMAT_NC1HWC0_C04:
      return "NC1HWC0_C04";
    case ACL_FORMAT_HWCN:
      return "HWCN";
    case ACL_FORMAT_NDHWC:
      return "NDHWC";
    case ACL_FORMAT_FRACTAL_NZ:
      return "FRACTAL_NZ";
    case ACL_FORMAT_NCDHW:
      return "NCDHW";
    case ACL_FORMAT_NDC1HWC0:
      return "NDC1HWC0";
    case ACL_FRACTAL_Z_3D:
      return "FRACTAL_Z_3D";
    default:
      return "UNDEFINED";
  }
}

template <typename T>
inline std::string VectorToString(const std::vector<T> &values) {
  std::stringstream ss;
  for (auto iter = values.begin(); iter != values.end(); ++iter) {
    ss << *iter;
    if (iter != values.end() - 1) {
      ss << ", ";
    }
  }
  return ss.str();
}

std::string AclTensorDescString(const AclDumpString &desc) {
  std::stringstream ss;
  ss << "[TensorDesc] ";
  ss << "DataType = " << desc.data_type;
  ss << ", Origin Format = " << desc.ori_format;
  ss << ", Origin Shape = " << desc.ori_shape;
  ss << ", Device Format = " << desc.dev_format;
  ss << ", Device Shape = " << desc.dev_shape;
  return ss.str();
}

AclDumpString DumpAclString(const aclDataType data_type, const ShapeVector &ori_shape, const ShapeVector &dev_shape,
                            const aclFormat ori_format, const aclFormat dev_format) {
  AclDumpString dump;
  dump.data_type = aclDatatypeToStr(data_type);
  dump.ori_format = aclFormatToStr(ori_format);
  dump.dev_format = aclFormatToStr(dev_format);
  dump.ori_shape = VectorToString(ori_shape);
  dump.dev_shape = VectorToString(dev_shape);
  return dump;
}

std::vector<std::vector<int64_t>> GetListListAttrBool(const ValuePtrList &value_sequence) {
  std::vector<std::vector<int64_t>> value_lists;
  for (const auto &val : value_sequence) {
    if (!val->isa<ValueSequence>()) {
      continue;
    }
    auto uint8_value = GetValue<std::vector<uint8_t>>(val);
    std::vector<int64_t> tmp;
    (void)std::transform(uint8_value.begin(), uint8_value.end(), std::back_inserter(tmp),
                         [](uint8_t num) { return static_cast<int64_t>(num); });
    (void)value_lists.emplace_back(tmp);
  }
  return value_lists;
}

std::vector<std::vector<int64_t>> GetListListAttrInt(const ValuePtrList &value_sequence) {
  std::vector<std::vector<int64_t>> value_lists;
  for (const auto &val : value_sequence) {
    if (!val->isa<ValueSequence>()) {
      continue;
    }
    (void)value_lists.emplace_back(GetValue<std::vector<int64_t>>(val));
  }
  return value_lists;
}

std::vector<std::vector<int64_t>> GetListListAttrFloat(const ValuePtrList &value_sequence) {
  std::vector<std::vector<int64_t>> value_lists;
  for (const auto &val : value_sequence) {
    if (!val->isa<ValueSequence>()) {
      continue;
    }
    auto float_value = GetValue<std::vector<float>>(val);
    std::vector<int64_t> tmp;
    (void)std::transform(float_value.begin(), float_value.end(), std::back_inserter(tmp), FloatToLong);
    (void)value_lists.emplace_back(tmp);
  }
  return value_lists;
}
}  // namespace

void AclConverter::ConvertToAclInput(const std::vector<AddressPtr> &inputs,
                                     const std::vector<TensorParams> &input_params) {
  // TODO(XXX): Remove node

  // TODO(XXX): Get input real index

  // TODO(XXX): Get Host mem operator

  // TODO(XXX): Ori format nd/nchw
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto [acl_desc, acl_data] = ConvertTensorToAclDesc(inputs[i], input_params[i]);
    runner_.AddInput(acl_desc, acl_data);
  }
}

void AclConverter::ConvertToAclOutput(const std::vector<AddressPtr> &outputs,
                                      const std::vector<TensorParams> &output_params) {
  for (size_t i = 0; i < outputs.size(); ++i) {
    MS_LOG(INFO) << "wyc debug, ConvertToAclOutput: " << i;
    auto [acl_desc, acl_data] = ConvertTensorToAclDesc(outputs[i], output_params[i], false);
    runner_.AddOutput(acl_desc, acl_data);
  }
}

void AclConverter::ConvertInputToAclAttr(const std::vector<tensor::TensorPtr> &inputs, const size_t &input_idx,
                                         const std::string &attr_name) {
  if (input_idx >= inputs.size() || input_idx < 0) {
    MS_LOG(EXCEPTION) << "Invalid input index:" << input_idx << " should be less " << inputs.size()
                      << " and bigger than 0";
  }
  auto tensor_vavlue = CreateValueFromTensor(inputs[input_idx]);
  SetAclAttr(attr_name, tensor_vavlue);
}

void AclConverter::ConvertToAclAttr(const mindspore::HashMap<std::string, ValuePtr> &attrs,
                                    const std::string &prim_name) {
  for (auto [attr_name, attr_value] : attrs) {
    auto info = GeAdapterManager::GetInstance().GetInfo(prim_name, true);
    auto ge_attr_name = info->GetAttrNameByMsAttrName(attr_name);
    if (ge_attr_name == "") {
      continue;
    }
    SetAclAttr(ge_attr_name, attr_value);
  }
}

void AclConverter::ConvertToAclOpType(const std::string &prim_name) {
  auto info = GeAdapterManager::GetInstance().GetInfo(prim_name, true);
  auto op_type = info->op_type();
  runner_.SetName(op_type);
}

aclDataType AclConverter::ConvertType(TypeId type) const {
  static constexpr aclDataType kDataTypeToAclDataTypeTable[static_cast<int64_t>(kNumberTypeEnd)] = {
#define DEFINE_ENUM(_1, n) n,
    AT_ALL_MINDSPORE_TYPE_AND_ACL_DATATYPE_PAIR(DEFINE_ENUM)
#undef DEFINE_ENUM
  };
  if (type <= kNumberTypeBegin || type >= kNumberTypeEnd) {
    MS_LOG(EXCEPTION) << "Invalid datatype:" << type;
  }
  // TODO(XXX): REMOVE
  MS_LOG(INFO) << "wyc debug, ConvertType: " << TypeIdToString(type);
  auto acl_type = kDataTypeToAclDataTypeTable[type - kNumberTypeBegin - 1];
  if (acl_type == ACL_DT_UNDEFINED) {
    MS_LOG(EXCEPTION) << "Invalid datatype:" << type;
  }
  return acl_type;
}

aclFormat AclConverter::ConvertFormat(const std::string &format) const {
  auto iter = kMsFormatToAclFormat.find(format);
  if (iter == kMsFormatToAclFormat.end()) {
    MS_LOG(EXCEPTION) << "Invalid format:" << format;
  }
  return iter->second;
}

std::pair<aclTensorDesc *, aclDataBuffer *> AclConverter::ConvertTensorToAclDesc(const AddressPtr &address,
                                                                                 const TensorParams &params,
                                                                                 bool is_input) {
  AclTensorDescMaker tensor;
  // TODO(XXX): ND/NCHW

  auto acl_data_type = ConvertType(params.data_type);
  auto acl_ori_format = ConvertFormat(params.ori_format);
  auto acl_dev_format = ConvertFormat(params.dev_format);
  auto acl_desc = tensor.Create(acl_data_type, params.ori_shape, acl_ori_format)
                    .SetShape(params.dev_shape)
                    .SetFormat(acl_dev_format)
                    .Get();
  MS_EXCEPTION_IF_NULL(acl_desc);

  MS_EXCEPTION_IF_NULL(address->addr);
  AclTensorBufferMaker data(address->addr, address->size);
  auto acl_data = data.Get();
  MS_EXCEPTION_IF_NULL(acl_data);

  // Dump info
  auto dump_str = DumpAclString(acl_data_type, params.ori_shape, params.dev_shape, acl_ori_format, acl_dev_format);
  if (is_input) {
    (void)input_str_.emplace_back(std::move(dump_str));
  } else {
    (void)output_str_.emplace_back(std::move(dump_str));
  }

  return std::make_pair(acl_desc, acl_data);
}

void AclConverter::SetAclAttr(const std::string &attr_name, const ValuePtr &value) {
  if (value->isa<BoolImm>()) {
    runner_.AddAttr(attr_name, GetValue<bool>(value));
  } else if (value->isa<Int64Imm>()) {
    runner_.AddAttr(attr_name, GetValue<int64_t>(value));
  } else if (value->isa<Int32Imm>()) {
    runner_.AddAttr(attr_name, static_cast<int64_t>(GetValue<int>(value)));
  } else if (value->isa<FP32Imm>()) {
    runner_.AddAttr(attr_name, GetValue<float>(value));
  } else if (value->isa<StringImm>()) {
    runner_.AddAttr(attr_name, GetValue<std::string>(value));
  } else if (value->isa<ValueSequence>()) {
    SetListAttr(attr_name, value);
  } else {
    MS_LOG(INFO) << "Currently not support to Add the attr '" << attr_name << "' with value: " << value->ToString()
                 << ", perhaps you should add more supported type.";
  }
}

void AclConverter::SetListListAttr(const std::string &attr_name, const ValuePtr &value) {
  const auto &value_sequence = value->cast<ValueSequencePtr>()->value();
  if (value_sequence.size() <= 0) {
    return;
  }
  auto val = value_sequence[0];
  std::vector<std::vector<int64_t>> value_list;
  if (val->isa<ValueSequence>()) {
    const auto &sub_value_sequence = val->cast<ValueSequencePtr>()->value();
    auto sub_val = sub_value_sequence[0];
    if (sub_val->isa<BoolImm>()) {
      value_list = GetListListAttrBool(value_sequence);
    } else if (sub_val->isa<Int64Imm>()) {
      value_list = GetListListAttrInt(value_sequence);
    } else if (sub_val->isa<FP32Imm>()) {
      value_list = GetListListAttrFloat(value_sequence);
    } else {
      MS_LOG(INFO) << "Currently not support to Add the attr '" << attr_name << "' with value: " << value->ToString()
                   << ", perhaps you should add more supported type.";
      return;
    }
    runner_.AddAttr(attr_name, value_list);
  }
}

void AclConverter::SetListAttr(const std::string &attr_name, const ValuePtr &value) {
  MS_EXCEPTION_IF_NULL(value);
  const auto &value_sequence = value->cast<ValueSequencePtr>()->value();
  if (value_sequence.size() <= 0) {
    std::vector<int64_t> empty_vec = {};
    runner_.AddAttr(attr_name, empty_vec);
    return;
  }

  auto val = value_sequence[0];
  if (val->isa<BoolImm>()) {
    runner_.AddAttr(attr_name, GetValue<std::vector<uint8_t>>(value));
  } else if (val->isa<Int64Imm>()) {
    runner_.AddAttr(attr_name, GetValue<std::vector<int64_t>>(value));
  } else if (val->isa<Int32Imm>()) {
    auto value_list = GetValue<std::vector<int>>(value);
    std::vector<int64_t> value_list_int64;
    std::transform(value_list.begin(), value_list.end(), std::back_inserter(value_list_int64),
                   [](const int val) { return IntToLong(val); });
    runner_.AddAttr(attr_name, value_list_int64);
  } else if (val->isa<FP32Imm>()) {
    auto value_list = GetValue<std::vector<float>>(value);
    runner_.AddAttr(attr_name, value_list);
  } else if (val->isa<StringImm>()) {
    auto value_list = GetValue<std::vector<std::string>>(value);
    runner_.AddAttr(attr_name, value_list);
  } else if (val->isa<ValueSequence>()) {
    SetListListAttr(attr_name, value);
  } else {
    MS_LOG(INFO) << "Currently not support to Add the attr '" << attr_name << "' with value: " << value->ToString()
                 << ", perhaps you should add more supported type.";
  }
}

std::string AclConverter::DebugString() const {
  std::stringstream ss;
  ss << "[AclLaunchInfo]OpType:" << runner_.GetName() << ",";
  for (size_t i = 0; i < input_str_.size(); ++i) {
    ss << "InputDesc[" << i << "]:";
    ss << AclTensorDescString(input_str_[i]) << " ";
  }

  for (size_t i = 0; i < output_str_.size(); ++i) {
    ss << "OutputDesc[" << i << "]:";
    ss << AclTensorDescString(output_str_[i]) << " ";
  }
  return ss.str();
}
}  // namespace transform
}  // namespace mindspore
