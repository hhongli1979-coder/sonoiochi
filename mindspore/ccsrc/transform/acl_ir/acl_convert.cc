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
#include "transform/graph_ir/op_adapter_util.h"

namespace mindspore::transform {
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
                                                                      {kOpFormat_NC1HWC0, ACL_FORMAT_NC1HWC0},
                                                                      {kOpFormat_FRAC_Z, ACL_FORMAT_FRACTAL_Z},
                                                                      {kOpFormat_FRAC_NZ, ACL_FORMAT_FRACTAL_NZ},
                                                                      {kOpFormat_NCDHW, ACL_FORMAT_NCDHW}};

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
}  // namespace

template <typename ConvertType>
void AttrHelper<ConvertType>::ConvertValueToRealType(const ValuePtr &value, const std::string &attr_name,
                                                     AclConverter &acl_converter, TensorParams *param) {
  MS_EXCEPTION_IF_NULL(value);
  attr_name_ = attr_name;

  auto sub_converter = static_cast<ConvertType *>(this);
  // Set datatype
  if (param != nullptr && value->isa<Scalar>()) {
    auto scalar_type = value->type();
    MS_EXCEPTION_IF_NULL(scalar_type);
    TypeId scalar_type_id = scalar_type->type_id();
    param->data_type = scalar_type_id;
  }

  if (value->isa<BoolImm>()) {
    sub_converter->ConvertValue(value, AttrDeclType<bool>(), acl_converter, param);
  } else if (value->isa<Int64Imm>()) {
    sub_converter->ConvertValue(value, AttrDeclType<int64_t>(), acl_converter, param);
  } else if (value->isa<Int32Imm>()) {
    sub_converter->ConvertValue(value, AttrDeclType<int32_t>(), acl_converter, param);
  } else if (value->isa<FP32Imm>()) {
    sub_converter->ConvertValue(value, AttrDeclType<float>(), acl_converter, param);
  } else if (value->isa<StringImm>()) {
    sub_converter->ConvertValue(value, AttrDeclType<std::string>(), acl_converter, param);
  } else if (value->isa<GeDataTypeImm>()) {
    sub_converter->ConvertValue(value, AttrDeclType<::ge::DataType>(), acl_converter, param);
  } else if (value->isa<ValueSequence>()) {
    ConvertListAttr(value, acl_converter, param);
  } else {
    MS_LOG(EXCEPTION) << "Currently not support to Add the attr '" << attr_name << "' with value: " << value->ToString()
                      << ", perhaps you should add more supported type.";
  }
}

template <typename ConvertType>
void AttrHelper<ConvertType>::ConvertListAttr(const ValuePtr &value, AclConverter &acl_converter, TensorParams *param) {
  const auto &value_sequence = value->cast<ValueSequencePtr>()->value();
  ShapeVector shape;
  TypePtr type_ptr;
  GetValueSequenceDataTypeAndShape(value_sequence, type_ptr, shape);
  MS_EXCEPTION_IF_NULL(type_ptr);
  TypeId type_id = type_ptr->type_id();
  if (param != nullptr) {
    param->data_type = type_id;
    param->ori_shape = shape;
    param->dev_shape = shape;
  }

  auto sub_converter = static_cast<ConvertType *>(this);
  if (shape.size() > 1) {
    if (type_id == TypeId::kNumberTypeInt64) {
      sub_converter->ConvertValue(value, AttrDeclType<std::vector<std::vector<int64_t>>>(), shape, acl_converter,
                                  param);
    } else {
      MS_LOG(EXCEPTION) << "Currently not support to convert input with value: " << value->ToString()
                        << ", perhaps you should add more supported type: " << TypeIdToString(type_id);
    }
  } else {
    if (type_id == TypeId::kNumberTypeBool) {
      sub_converter->ConvertValue(value, AttrDeclType<std::vector<uint8_t>>(), acl_converter, param);
    } else if (type_id == TypeId::kNumberTypeFloat) {
      sub_converter->ConvertValue(value, AttrDeclType<std::vector<float>>(), acl_converter, param);
    } else if (type_id == TypeId::kNumberTypeFloat32) {
      sub_converter->ConvertValue(value, AttrDeclType<std::vector<float>>(), acl_converter, param);
    } else if (type_id == TypeId::kNumberTypeInt32) {
      sub_converter->ConvertValue(value, AttrDeclType<std::vector<int32_t>>(), acl_converter, param);
    } else if (type_id == TypeId::kNumberTypeInt64) {
      sub_converter->ConvertValue(value, AttrDeclType<std::vector<int64_t>>(), acl_converter, param);
    } else if (type_id == TypeId::kObjectTypeString) {
      sub_converter->ConvertValue(value, AttrDeclType<std::vector<std::string>>(), acl_converter, param);
    } else {
      MS_LOG(EXCEPTION) << "Currently not support to convert input with value: " << value->ToString()
                        << ", perhaps you should add more supported type: " << TypeIdToString(type_id);
    }
  }
}

template <typename ConvertType>
void AttrHelper<ConvertType>::GetValueSequenceDataTypeAndShape(const ValuePtrList &value_sequence, TypePtr &data_type,
                                                               ShapeVector &shape) {
  if (value_sequence.size() == 0) {
    MS_LOG(EXCEPTION) << "value sequence is empty, failed to get data type";
  }
  shape.push_back(value_sequence.size());
  auto val = value_sequence[0];
  if (val->isa<Scalar>()) {
    data_type = val->type();
    MS_EXCEPTION_IF_NULL(data_type);
  }
  if (val->isa<ValueSequence>()) {
    const auto &sub_sequence = val->cast<ValueSequencePtr>()->value();
    GetValueSequenceDataTypeAndShape(sub_sequence, data_type, shape);
  }
}

void AclConverter::ConvertToAclInput(const PrimitivePtr &prim, std::map<uint32_t, tensor::TensorPtr> &host_inputs,
                                     const std::vector<AddressPtr> &inputs,
                                     const std::vector<TensorParams> &input_params) {
  auto &prim_name = prim->name();
  auto info = GeAdapterManager::GetInstance().GetInfo(prim_name, true);
  auto input_names = info->input_names();
  auto flags = info->GetInputMappingFlags();

  if ((flags & GeTensorInfo::kEmptyInput) != 0) {
    return;
  }

  // NOTE: Key of `input_params` is input index of mindspore operator prototype in MS->GE op adapter
  // this lambda function is used to process operator not containing dynamic input
  auto get_input_param = [&inputs, &host_inputs, &prim](
                           size_t ms_proto_idx, size_t ms_real_idx) -> std::pair<AddressPtr, tensor::TensorPtr> {
    auto iter = host_inputs.find(ms_proto_idx);
    if (iter != host_inputs.end()) {
      return {nullptr, iter->second};
    }
    if (ms_real_idx >= inputs.size()) {
      MS_LOG(EXCEPTION) << "Failed to find input " << ms_proto_idx << " for " << prim->name();
    }
    return {inputs[ms_real_idx], nullptr};
  };

  // NOTE: real inputs params may less than `info->GetNumInputsOfMsOpProto()`, e.g. Conv2D without bias
  // grouped_real_inputs_.clear();
  size_t num_real_inputs = inputs.size();
  size_t ms_real_idx = 0;
  for (size_t ms_idx = 0; ms_idx < info->GetNumInputsOfMsOpProto(); ++ms_idx) {
    // skip attribute covnerted input
    auto attr_iter = info->attr_input_map().find(ms_idx);
    if ((attr_iter != info->attr_input_map().end()) && (prim->attrs().count(attr_iter->second) > 0)) {
      MS_LOG(INFO) << "Skip input " << ms_idx << " converted from attribute " << attr_iter->second;
      continue;
    }

    if (ms_real_idx >= num_real_inputs) {
      break;
    }

    auto opt_ge_input_info = info->GetOptGeInputByMsInputIndex(ms_idx);
    // mindpore input mapped to GE attribute
    if (!opt_ge_input_info.has_value()) {
      MS_LOG(INFO) << "Not found matched GE input for mindspore input idx:" << ms_idx << " of primitive " << prim_name;
      ms_real_idx += 1;
      continue;
    }

    auto &ge_input_info = opt_ge_input_info.value();
    size_t count = (ge_input_info.type == ::ge::kIrInputDynamic ? num_folded_inputs_ : 1);
    size_t ge_start_idx = (ge_input_info.is_after_dynamic ? ge_input_info.index + count - 1 : ge_input_info.index);

    for (size_t i = 0; i < count; i++) {
      auto [dev_address, host_tensor] = get_input_param(ms_idx, ms_real_idx + i);
      std::string arg_name =
        (ge_input_info.type == ::ge::kIrInputDynamic ? input_names[ms_idx] + std::to_string(i) : input_names[ms_idx]);
      size_t acl_real_input_idx = ge_start_idx + i;
      MS_LOG(INFO) << "wyc debug, ConvertToAclInput, fill acl real input " << acl_real_input_idx
                   << " use ms real input " << ms_real_idx;
      auto [acl_desc, acl_data] =
        ConvertTensorToAclDesc(dev_address, input_params[ms_real_idx], arg_name, true, host_tensor);
      runner_.SetInput(acl_real_input_idx, acl_desc, acl_data);
    }

    ms_real_idx += count;
  }
}

void AclConverter::ConvertToAclOutput(const std::string &kernel_name, const std::vector<AddressPtr> &outputs,
                                      const std::vector<TensorParams> &output_params) {
  // Get output real index
  auto info = GeAdapterManager::GetInstance().GetInfo(kernel_name, true);
  auto flags = info->GetOutputMappingFlags();
  auto output_names = info->output_names();

  if ((flags & GeTensorInfo::kEmptyOutput) != 0) {
    return;
  }

  // No dynamic output and the output sequences of MindSpore and GE are same
  if ((flags & (GeTensorInfo::kDynamicOutput | GeTensorInfo::kPermutedOutput)) == 0) {
    for (size_t ms_idx = 0; ms_idx < outputs.size(); ++ms_idx) {
      auto [acl_desc, acl_data] =
        ConvertTensorToAclDesc(outputs[ms_idx], output_params[ms_idx], output_names[ms_idx], false);
      runner_.AddOutput(acl_desc, acl_data);
    }
    return;
  }

  // No dynamic output but have permuted outputs(i.e. the output sequence changed)
  if ((flags & GeTensorInfo::kDynamicOutput) == 0) {
    size_t num_ge_outputs = outputs.size();
    for (size_t ge_idx = 0; ge_idx < num_ge_outputs; ge_idx++) {
      int ms_idx = info->GetMsOutputByGeOutputIndex(ge_idx);
      // TODO(REMOVE)
      MS_LOG(WARNING) << "wyc debug, ConvertToAclOutput, fill acl real output " << ge_idx << " use ms real output "
                      << ms_idx;
      auto [acl_desc, acl_data] =
        ConvertTensorToAclDesc(outputs[ms_idx], output_params[ms_idx], output_names[ms_idx], false);
      runner_.AddOutput(acl_desc, acl_data);
    }
    return;
  }

  // Record index of dynamic output in `outputs`. Note: suppose there is only ONE dynamic output in `outputs`
  int dynamic_output_idx = -1;
  size_t num_dynamic_folded_outputs = outputs.size() - info->GetNumOutputsOfMsOpProto() + 1;
  // divide mindspore real outputs(flattened) into groups according to mindspore operator proto info
  // Key: GeOutputIdx, Value: MsRealOutputBeginIdx in outputs
  std::map<size_t, int> grouped_outputs;
  for (size_t ms_idx = 0; ms_idx < info->GetNumOutputsOfMsOpProto(); ++ms_idx) {
    auto &ge_output_info = info->GetGeOutputByMsOutputIndex(ms_idx);
    // already found dynamic output
    if (dynamic_output_idx >= 0) {
      if (ge_output_info.second == ::ge::kIrOutputDynamic) {
        MS_LOG(EXCEPTION) << "Operator " << kernel_name << " contains multiple dynamic outputs.";
      }
      // calculate real output begin index for output after dynamic output
      grouped_outputs[ge_output_info.first] = ms_idx + num_dynamic_folded_outputs - 1;
    } else {
      grouped_outputs[ge_output_info.first] = ms_idx;
    }

    if (ge_output_info.second == ::ge::kIrOutputDynamic) {
      dynamic_output_idx = ms_idx;
    }
  }

  // construct acl operator outputs according to the grouped mindspore outputs
  size_t acl_proto_output_idx = 0;
  size_t acl_real_output_idx = 0;
  // std::map default sort its keys ascendly
  for (auto &[ge_output_idx, ms_output_idx] : grouped_outputs) {
    // check the continuousness of ge output
    if (ge_output_idx != acl_proto_output_idx) {
      MS_LOG(EXCEPTION) << "Output " << acl_proto_output_idx << " is missing for " << kernel_name;
    }
    acl_proto_output_idx += 1;

    size_t cnt = (ms_output_idx == dynamic_output_idx ? num_dynamic_folded_outputs : 1);
    auto ori_output_name = output_names[ms_output_idx];
    for (size_t i = 0; i < cnt; i++) {
      size_t ms_idx = ms_output_idx + i;
      // TODO(REMOVE)
      MS_LOG(WARNING) << "wyc debug, ConvertToAclOutput, fill acl real output " << acl_real_output_idx
                      << " use ms real output " << ms_idx;
      auto output_name = ori_output_name;
      if (ms_output_idx == dynamic_output_idx) {
        output_name = ori_output_name + std::to_string(i);
      }
      auto [acl_desc, acl_data] = ConvertTensorToAclDesc(outputs[ms_idx], output_params[ms_idx], output_name, false);
      runner_.AddOutput(acl_desc, acl_data);
      acl_real_output_idx += 1;
    }
  }
}

void AclConverter::ConvertAttrToAclInput(const mindspore::HashMap<std::string, ValuePtr> &attrs,
                                         const std::string &kernel_name,
                                         std::map<uint32_t, tensor::TensorPtr> &inputs_on_host,
                                         std::vector<TensorParams> &params) {
  MS_LOG(DEBUG) << "Start convert attr to acl input";
  auto info = GeAdapterManager::GetInstance().GetInfo(kernel_name, true);
  auto input_names = info->input_names();
  for (const auto &[input_idx, ms_attr_name] : info->attr_input_map()) {
    auto iter = attrs.find(ms_attr_name);
    if (iter == attrs.end()) {
      MS_LOG(WARNING) << "Failed to get attr " << ms_attr_name << " for primitive " << kernel_name;
      continue;
    }

    auto opt_ge_input_info = info->GetOptGeInputByMsInputIndex(input_idx);
    // mindpore input mapped to GE attribute
    if (!opt_ge_input_info.has_value()) {
      MS_LOG(INFO) << "Not found matched GE input for mindspore input idx:" << input_idx << " of primitive "
                   << kernel_name;
      continue;
    }

    auto &ge_input_info = opt_ge_input_info.value();
    if (ge_input_info.type == ::ge::kIrInputDynamic) {
      MS_LOG(EXCEPTION) << "Mindspore attribute " << ms_attr_name << " mapped to a dynamic GE input";
    }
    size_t acl_real_input_idx =
      (ge_input_info.is_after_dynamic ? ge_input_info.index + num_folded_inputs_ - 1 : ge_input_info.index);

    AttrToInputConverter attr_coverter;
    TensorParams new_params;
    attr_coverter.ConvertValueToRealType(iter->second, ms_attr_name, *this, &new_params);
    auto input_tensor = attr_coverter.GetTensor();
    inputs_on_host.emplace(std::pair{input_idx, input_tensor});
    auto [acl_desc, acl_data] = ConvertTensorToAclDesc(nullptr, new_params, input_names[input_idx], true, input_tensor);
    runner_.SetInput(acl_real_input_idx, acl_desc, acl_data);
    MS_LOG(INFO) << "Fill acl real input " << acl_real_input_idx << " with attribute " << ms_attr_name
                 << " of primitive " << kernel_name;
  }
  MS_LOG(DEBUG) << "Convert attr to acl input over";
}

void AclConverter::ConvertInputToAclAttr(const std::map<uint32_t, tensor::TensorPtr> &inputs,
                                         const std::string &kernel_name) {
  MS_LOG(DEBUG) << "Start convert input to acl attr";
  auto info = GeAdapterManager::GetInstance().GetInfo(kernel_name, true);
  for (const auto &[input_idx, attr_name] : info->input_attr_map()) {
    auto iter = inputs.find(input_idx);
    if (iter == inputs.end()) {
      MS_LOG(ERROR) << "failed to get input [" << input_idx << "] for primitive " << kernel_name;
      continue;
    }
    auto tensor_value = CreateValueFromTensor(iter->second);
    ValuePtr ge_attr_value;
    info->GetGeAttrValueByMsInputValue(input_idx, tensor_value, ge_attr_value);

    AttrConverter attr_coverter;
    attr_coverter.ConvertValueToRealType(ge_attr_value, attr_name, *this);
  }
  MS_LOG(DEBUG) << "Convert input to acl attr over";
}

void AclConverter::ConvertToAclAttr(const mindspore::HashMap<std::string, ValuePtr> &attrs,
                                    const std::string &prim_name, std::vector<std::string> *ms_attr_str) {
  MS_EXCEPTION_IF_NULL(ms_attr_str);
  MS_LOG(INFO) << "Start convert mindspore attr to acl attr";
  auto info = GeAdapterManager::GetInstance().GetInfo(prim_name, true);
  auto ms_ge_attr_map = info->attr_map();

  for (const auto &[ms_attr_name, ge_attr_name] : ms_ge_attr_map) {
    ValuePtr attr_value = nullptr;
    if (attrs.count(ms_attr_name) != 0) {
      attr_value = attrs.at(ms_attr_name);
    }
    ValuePtr ge_attr_value;
    info->GetGeAttrValueByMsAttrValue(ms_attr_name, attr_value, ge_attr_value);

    // Dump Info
    std::stringstream ss;
    ss << "attr name: " << ms_attr_name << ", value: " << ge_attr_value->ToString();
    (void)ms_attr_str->emplace_back(ss.str());

    AttrConverter attr_coverter;
    attr_coverter.ConvertValueToRealType(ge_attr_value, ge_attr_name, *this);
  }
  MS_LOG(INFO) << "convert mindspore attr to acl attr over";
}

void AclConverter::ConvertToAclOpType(const std::string &prim_name) {
  auto info = GeAdapterManager::GetInstance().GetInfo(prim_name, true);
  auto op_type = info->op_type();
  runner_.SetName(op_type);
}

void AclConverter::ResetAclOpInputs(const PrimitivePtr &prim) {
  auto prim_name = prim->name();
  auto info = GeAdapterManager::GetInstance().GetInfo(prim_name, true);
  auto flags = info->GetInputMappingFlags();
  size_t num_max_inputs = info->GetNumInputsOfMsOpProto();

  if (flags & GeTensorInfo::kDynamicInput) {
    std::vector<int64_t> dyn_input_sizes = {};
    if (prim->HasAttr(kAttrDynInputSizes)) {
      dyn_input_sizes = GetValue<std::vector<int64_t>>(prim->GetAttr(kAttrDynInputSizes));
    }
    if (dyn_input_sizes.size() != 1) {
      MS_LOG(EXCEPTION) << "Attribute " << kAttrDynInputSizes << " of primitive " << prim_name << " is "
                        << dyn_input_sizes << ", of which size is not 1";
    }
    num_folded_inputs_ = dyn_input_sizes[0];
    num_max_inputs = info->GetNumInputsOfMsOpProto() + num_folded_inputs_ - 1;
  }

  runner_.ResizeOpInputs(num_max_inputs);
  for (size_t i = 0; i < num_max_inputs; ++i) {
    runner_.SetInput(i, nullptr, nullptr);
  }
}

aclDataType AclConverter::ConvertType(TypeId type) {
  static constexpr aclDataType kDataTypeToAclDataTypeTable[static_cast<int64_t>(kNumberTypeEnd)] = {
#define DEFINE_ENUM(_1, n) n,
    AT_ALL_MINDSPORE_TYPE_AND_ACL_DATATYPE_PAIR(DEFINE_ENUM)
#undef DEFINE_ENUM
  };
  if (type == kMetaTypeNone) {
    return ACL_DT_UNDEFINED;
  }
  if (type <= kNumberTypeBegin || type >= kNumberTypeEnd) {
    MS_LOG(EXCEPTION) << "Invalid datatype:" << type;
  }
  MS_LOG(INFO) << "wyc debug, ConvertType: " << TypeIdToString(type);
  auto acl_type = kDataTypeToAclDataTypeTable[type - kNumberTypeBegin - 1];
  if (acl_type == ACL_DT_UNDEFINED) {
    MS_LOG(EXCEPTION) << "Invalid datatype:" << type;
  }
  return acl_type;
}

aclFormat AclConverter::ConvertFormat(const std::string &format) {
  auto iter = kMsFormatToAclFormat.find(format);
  if (iter == kMsFormatToAclFormat.end()) {
    MS_LOG(EXCEPTION) << "Invalid format:" << format;
  }
  return iter->second;
}

std::pair<aclTensorDesc *, aclDataBuffer *> AclConverter::ConvertTensorToAclDesc(const AddressPtr &address,
                                                                                 const TensorParams &params,
                                                                                 const std::string &desc_name,
                                                                                 bool is_input,
                                                                                 tensor::TensorPtr host_tensor) {
  AclTensorDescMaker tensor;
  AclDumpString dump_str;

  // Create desc.
  aclTensorDesc *acl_desc = nullptr;
  if (params.data_type == kMetaTypeNone) {
    acl_desc = tensor.Create(ACL_DT_UNDEFINED, ACL_FORMAT_UNDEFINED)
                 .SetTensorPlaceMent(ACL_MEMTYPE_HOST_COMPILE_INDEPENDENT)
                 .SetName(desc_name)
                 .Get();
  } else {
    auto acl_data_type = ConvertType(params.data_type);
    auto acl_ori_format = ConvertFormat(params.ori_format);
    auto acl_dev_format = ConvertFormat(params.dev_format);
    if (host_tensor == nullptr) {
      acl_desc = tensor.Create(acl_data_type, params.ori_shape, acl_ori_format)
                   .SetShape(params.dev_shape)
                   .SetFormat(acl_dev_format)
                   .SetName(desc_name)
                   .Get();
    } else {
      acl_desc = tensor.Create(acl_data_type, params.ori_shape, acl_ori_format)
                   .SetTensorPlaceMent(ACL_MEMTYPE_HOST)
                   .SetName(desc_name)
                   .Get();
    }
    dump_str = DumpAclString(acl_data_type, params.ori_shape, params.dev_shape, acl_ori_format, acl_dev_format);
  }
  MS_EXCEPTION_IF_NULL(acl_desc);

  // Create buf.
  auto buffer_maker = host_tensor != nullptr ? std::make_shared<AclTensorBufferMaker>(host_tensor)
                                             : std::make_shared<AclTensorBufferMaker>(address->addr, address->size);
  auto acl_data = buffer_maker->Get();
  MS_EXCEPTION_IF_NULL(acl_data);

  // Dump info
  if (is_input) {
    (void)input_str_.emplace_back(std::move(dump_str));
  } else {
    (void)output_str_.emplace_back(std::move(dump_str));
  }

  return std::make_pair(acl_desc, acl_data);
}

template <typename T>
void AclConverter::AclRunnerAddAttr(const std::string &attrName, T value) {
  runner_.AddAttr(attrName, value);
  std::stringstream ss;
  ss << "attr name: " << attrName << ", value: " << value;
  attr_map_str_.emplace_back(ss.str());
  MS_LOG(INFO) << "set acl attr:" << attrName << " value:" << value;
}

std::string AclConverter::DebugString() const {
  std::stringstream ss;
  ss << "[AclLaunchInfo]OpType:" << runner_.GetName() << std::endl;
  for (size_t i = 0; i < input_str_.size(); ++i) {
    ss << "InputDesc[" << i << "]:";
    ss << AclTensorDescString(input_str_[i]) << std::endl;
  }
  for (size_t i = 0; i < attr_map_str_.size(); ++i) {
    ss << "Attr[" << i << "] " << attr_map_str_[i] << std::endl;
  }
  for (size_t i = 0; i < output_str_.size(); ++i) {
    ss << "OutputDesc[" << i << "]:";
    ss << AclTensorDescString(output_str_[i]) << std::endl;
  }
  return ss.str();
}

void AclConverter::Run(void *stream_ptr) { runner_.Run(stream_ptr, is_need_retrieve_output_shape_); }

void AclConverter::Reset() {
  runner_.Reset();
  input_str_.clear();
  output_str_.clear();
  attr_map_str_.clear();
}
}  // namespace mindspore::transform
