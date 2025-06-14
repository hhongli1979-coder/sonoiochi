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

#include "include/common/utils/primfunc_utils.h"
#include "include/common/utils/convert_utils_py.h"

namespace mindspore::ops {
std::string EnumToString(OP_DTYPE dtype) {
  static const std::unordered_map<OP_DTYPE, std::string> kEnumToStringMap = {
    {OP_DTYPE::DT_BOOL, "bool"},
    {OP_DTYPE::DT_INT, "int"},
    {OP_DTYPE::DT_FLOAT, "float"},
    {OP_DTYPE::DT_NUMBER, "Number"},
    {OP_DTYPE::DT_TENSOR, "Tensor"},
    {OP_DTYPE::DT_STR, "string"},
    {OP_DTYPE::DT_ANY, "Any"},
    {OP_DTYPE::DT_TUPLE_BOOL, "tuple of bool"},
    {OP_DTYPE::DT_TUPLE_INT, "tuple of int"},
    {OP_DTYPE::DT_TUPLE_FLOAT, "tuple of float"},
    {OP_DTYPE::DT_TUPLE_NUMBER, "tuple of Number"},
    {OP_DTYPE::DT_TUPLE_TENSOR, "tuple of Tensor"},
    {OP_DTYPE::DT_TUPLE_STR, "tuple of string"},
    {OP_DTYPE::DT_TUPLE_ANY, "tuple of Any"},
    {OP_DTYPE::DT_LIST_BOOL, "list of bool"},
    {OP_DTYPE::DT_LIST_INT, "list of int"},
    {OP_DTYPE::DT_LIST_FLOAT, "list of float"},
    {OP_DTYPE::DT_LIST_NUMBER, "list of number"},
    {OP_DTYPE::DT_LIST_TENSOR, "list of tensor"},
    {OP_DTYPE::DT_LIST_STR, "list of string"},
    {OP_DTYPE::DT_LIST_ANY, "list of Any"},
    {OP_DTYPE::DT_TYPE, "mstype"},
    {OP_DTYPE::DT_NONE, "None"},
  };

  auto it = kEnumToStringMap.find(dtype);
  if (it == kEnumToStringMap.end()) {
    MS_LOG(INTERNAL_EXCEPTION) << "Failed to map Enum[" << dtype << "] to String.";
  }
  return it->second;
}

namespace {
static inline std::string GetRealTypeByHandler(const std::string &type, const std::string &handler) {
  if (handler.empty()) {
    return type;
  }
  static const std::unordered_map<std::string, std::string> handler_to_src_type{{"dtype_to_type_id", "mindspore.dtype"},
                                                                                {"str_to_enum", "string"}};
  const auto iter = handler_to_src_type.find(handler);
  return iter != handler_to_src_type.end() ? iter->second : type;
}

static inline std::string GetRealInputType(const ops::OpInputArg &op_arg) {
  return GetRealTypeByHandler(EnumToString(op_arg.arg_dtype_), op_arg.arg_handler_);
}

static inline std::vector<std::string> GetRealTypes(const std::vector<std::string> &op_type_list,
                                                    const std::vector<OpInputArg> &input_args) {
  if (input_args.size() != op_type_list.size()) {
    MS_LOG_EXCEPTION << "size of input_args and op_type_list should be equal, but got " << input_args.size() << " vs "
                     << op_type_list.size();
  }
  std::vector<std::string> real_types(op_type_list.size());
  for (size_t i = 0; i < op_type_list.size(); ++i) {
    real_types[i] = GetRealTypeByHandler(op_type_list[i], input_args[i].arg_handler_);
  }
  return real_types;
}

std::string BuildOpArgString(const ops::OpInputArg &op_arg) {
  std::stringstream ss;
  ss << op_arg.arg_name_ << "=<";
  for (const auto &dtype : op_arg.cast_dtype_) {
    ss << EnumToString(dtype) << ", ";
  }
  ss << GetRealInputType(op_arg);
  if (op_arg.is_optional_) {
    ss << ", None";
  }
  ss << ">, ";
  return ss.str();
}

std::string TruncateArgString(const std::string &arg_str) {
  constexpr size_t truncate_offset = 2;
  if (arg_str.empty()) {
    return "";
  }
  auto truncated_str = arg_str;
  return truncated_str.replace(truncated_str.end() - truncate_offset, truncated_str.end(), "");
}
}  // namespace

std::string BuildOpErrorMsg(const OpDefPtr &op_def, const std::vector<std::string> &op_type_list) {
  std::stringstream init_arg_ss;
  std::stringstream input_arg_ss;
  for (const auto &op_arg : op_def->args_) {
    auto op_arg_str = BuildOpArgString(op_arg);
    if (op_arg.as_init_arg_) {
      init_arg_ss << op_arg_str;
    } else {
      input_arg_ss << op_arg_str;
    }
  }
  auto init_arg_str = TruncateArgString(init_arg_ss.str());
  auto input_arg_str = TruncateArgString(input_arg_ss.str());

  std::stringstream real_init_arg_ss;
  std::stringstream real_input_arg_ss;
  auto real_op_type_list = GetRealTypes(op_type_list, op_def->args_);
  for (size_t i = 0; i < real_op_type_list.size(); i++) {
    const auto &op_arg = op_def->args_[i];
    if (op_arg.as_init_arg_) {
      real_init_arg_ss << op_arg.arg_name_ << "=" << real_op_type_list[i] << ", ";
    } else {
      real_input_arg_ss << op_arg.arg_name_ << "=" << real_op_type_list[i] << ", ";
    }
  }
  auto real_init_arg_str = TruncateArgString(real_init_arg_ss.str());
  auto real_input_arg_str = TruncateArgString(real_input_arg_ss.str());

  std::stringstream ss;
  ss << "Failed calling " << op_def->name_ << " with \"" << op_def->name_ << "(" << real_init_arg_str << ")("
     << real_input_arg_str << ")\"." << std::endl;
  ss << "The valid calling should be: " << std::endl;
  ss << "\"" << op_def->name_ << "(" << init_arg_str << ")(" << input_arg_str << ")\".";
  return ss.str();
}

std::string BuildOpInputsErrorMsg(const OpDefPtr &op_def, const std::string &arg_name, const TypePtr &arg_type) {
  MS_EXCEPTION_IF_NULL(arg_type);
  std::stringstream inputs_ss;
  for (const auto &op_arg : op_def->args_) {
    if (op_arg.as_init_arg_) {
      continue;
    }
    inputs_ss << BuildOpArgString(op_arg);
  }
  auto inputs_str = TruncateArgString(inputs_ss.str());
  std::stringstream ss;
  ss << "Failed calling " << op_def->name_ << " with \"" << arg_name << "=" << arg_type->ToString() << "\".";
  ss << "\nThe valid calling should be: \"" << inputs_str << "\".";
  return ss.str();
}
}  // namespace mindspore::ops
