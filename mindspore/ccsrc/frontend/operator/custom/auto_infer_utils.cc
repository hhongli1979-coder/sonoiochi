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

#include "frontend/operator/custom/auto_infer_utils.h"
#ifndef _WIN32
#include <dlfcn.h>
#include <libgen.h>
#endif
#include <cstdio>
#include <optional>
#include "frontend/operator/custom/runner_setter.h"
#include "ir/anf.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "utils/file_utils.h"
#include "mindapi/base/type_id.h"

namespace mindspore {
namespace ops {
namespace {
constexpr auto kAutoInferFuncName = "AutoInfer";

std::string GetCurrentDir() {
#ifndef _WIN32
  Dl_info dl_info;
  if (dladdr(reinterpret_cast<void *>(GetCurrentDir), &dl_info) == 0) {
    MS_LOG(EXCEPTION) << "Get dladdr error";
    return "";
  }
  std::string curr_so_path = dl_info.dli_fname;
  return dirname(curr_so_path.data());
#else
  return "";
#endif
}

#define PROCESS_INPUT(Type, Container)                       \
  do {                                                       \
    auto value = input->GetValue();                          \
    MS_EXCEPTION_IF_NULL(value);                             \
    auto value_value = GetValue<Type>(value);                \
    Container.emplace_back(value_value);                     \
    (void)auto_infer_inputs.emplace_back(&Container.back()); \
  } while (0)

#define PROCESS_TUPLE_INPUT(Type)                          \
  do {                                                     \
    auto value = input->GetValue();                        \
    MS_EXCEPTION_IF_NULL(value);                           \
    auto value_value = GetValue<std::vector<Type>>(value); \
    (void)auto_infer_inputs->emplace_back(&value_value);   \
  } while (0)

TypeId GetTupleTypeId(const TypePtr &type) {
  MS_EXCEPTION_IF_NULL(type);
  auto tuple_type = type->cast<TuplePtr>();
  MS_EXCEPTION_IF_NULL(tuple_type);
  auto elements = tuple_type->elements();
  if (elements.empty()) {
    MS_LOG(EXCEPTION) << "There is no elements in " << tuple_type->ToString();
  }
  auto element = elements[0];
  MS_EXCEPTION_IF_NULL(element);
  auto element_type_id = element->type_id();
  return element_type_id;
}
}  // namespace

std::string AutoInferUtils::GenerateHeaderCode() {
  return R"(
#include <vector>
#include <string>
#include <typeinfo>
#include "ms_extension/common/tensor.h"
#include "frontend/operator/custom/func_register.h"

using namespace ms;

)";
}

std::string AutoInferUtils::GetCPPType(const AbstractBasePtr &input_args) {
  MS_EXCEPTION_IF_NULL(input_args);
  auto type = input_args->GetType();
  MS_EXCEPTION_IF_NULL(type);
  auto type_id = type->type_id();
  MS_LOG(DEBUG) << "Input type id: " << type_id << ", type:" << type->ToString();
  MS_VLOG(VL_CUSTOM_OP) << "Input type id: " << type_id << ", type:" << type->ToString();
  if (type_id == kObjectTypeTuple) {
    auto element_type_id = GetTupleTypeId(type);
    auto res = custom_infer_type_map.find(element_type_id);
    if (res == custom_infer_type_map.end()) {
      MS_LOG(EXCEPTION) << "Unsupported type: " << type->ToString();
    }
    return "std::vector<" + res->second + ">";
  } else {
    auto res = custom_infer_type_map.find(type_id);
    if (res == custom_infer_type_map.end()) {
      MS_LOG(EXCEPTION) << "Unsupported type: " << type->ToString();
    }
    return res->second;
  }
}

std::string AutoInferUtils::GenerateInferCode(const std::string &op_name,
                                              const std::vector<AbstractBasePtr> &input_args) {
  MS_LOG(DEBUG) << "Start generate infer code for " << op_name;
  MS_VLOG(VL_CUSTOM_OP) << "Start generate infer code for " << op_name;
  std::string parent_path = "./kernel_meta/auto_infer/";
  FileUtils::CreateNotExistDirs(parent_path, true);
  auto filename = parent_path + "auto_infer_" + op_name + ".cc";
  std::ofstream file(filename);
  if (!file.is_open()) {
    MS_LOG(EXCEPTION) << "Can not open file " << filename;
  }
  std::vector<std::string> cpp_types;
  for (const auto &input : input_args) {
    cpp_types.push_back(GetCPPType(input));
  }

  std::string func_args = "";
  std::string cast_code = "";
  std::string call_args = "";

  for (size_t i = 0; i < cpp_types.size(); ++i) {
    if (i > 0) {
      func_args += ", ";
      cast_code += "\n";
      call_args += ", ";
    }
    func_args += cpp_types[i] + " arg" + std::to_string(i);
    cast_code += cpp_types[i] + "* input" + std::to_string(i) + " = static_cast<" + cpp_types[i] + "*>(inputs[" +
                 std::to_string(i) + "]);";
    call_args += "*input" + std::to_string(i);
  }

  file << GenerateHeaderCode();
  file << "extern \"C\" std::vector<Tensor>" << kAutoInferFuncName
       << "(std::string op_name, std::vector<void*> inputs) {\n";
  file << "    using FuncType = std::vector<Tensor>(*)(" + func_args + ");\n";
  file << "    auto func_ptr = graph::get_function_ptr<FuncType>(op_name);\n";
  file << "    MS_EXCEPTION_IF_NULL(func_ptr);\n";
  file << cast_code;
  file << "\n    auto out_ms_tensor = func_ptr(" + call_args + ");\n";
  file << "    return out_ms_tensor;\n";
  file << "}\n\n";

  file.close();
  MS_LOG(DEBUG) << "End";
  MS_VLOG(VL_CUSTOM_OP) << "End";
  return filename;
}

std::string AutoInferUtils::GetTargetPath(const std::string &source_file) {
  std::optional<std::string> parent_path = "";
  std::optional<std::string> file_name = "";
  FileUtils::SplitDirAndFileName(source_file, &parent_path, &file_name);
  if (!file_name.has_value()) {
    MS_LOG_EXCEPTION << "Failed to get real path: " << source_file;
  }
  auto file_name_value = file_name.value();
  auto pos = file_name_value.find_last_of('.');
  if (pos == std::string::npos) {
    MS_LOG(EXCEPTION) << "Illegal file name: " << file_name_value;
  }
  auto target_file = parent_path.value() + "/" + file_name_value.substr(0, pos) + ".so";
  MS_LOG(DEBUG) << "Target file name: " << target_file;
  MS_VLOG(VL_CUSTOM_OP) << "Target file name: " << target_file;
  return target_file;
}

std::vector<std::string> AutoInferUtils::GetIncludeOption() {
  auto lib_path = GetCurrentDir();
  auto inner_parent_path = lib_path.substr(0, lib_path.find_last_of("/\\")) + "/include/";
  MS_LOG(DEBUG) << "Inner include path: " << inner_parent_path;
  MS_VLOG(VL_CUSTOM_OP) << "Inner include path: " << inner_parent_path;

  std::vector<std::string> include_paths;
  std::vector<std::string> inner_include_paths = {"third_party",
                                                  "third_party/robin_hood_hashing",
                                                  "third_party/securec/include",
                                                  "mindspore/core/include",
                                                  "mindspore/core/mindrt/include",
                                                  "mindspore/core/mindrt",
                                                  "mindspore/ops",
                                                  "mindspore/ops/kernel/include",
                                                  "mindspore/ccsrc",
                                                  "mindspore/ccsrc/include",
                                                  "mindspore/ccsrc/minddata/mindrecord/include"};
  for (const auto &item : inner_include_paths) {
    (void)include_paths.emplace_back("-I" + inner_parent_path + item);
  }

  (void)include_paths.emplace_back("-I" + inner_parent_path);
  (void)include_paths.emplace_back("-I/root/miniconda3/envs/jiaorui-py39/include/python3.9/");

  return include_paths;
}
std::vector<std::string> AutoInferUtils::GetLibraryOption() {
  auto lib_inner_path = GetCurrentDir();
  MS_LOG(DEBUG) << "Inner library path: " << lib_inner_path;
  MS_VLOG(VL_CUSTOM_OP) << "Inner library path: " << lib_inner_path;
  std::vector<std::string> inner_library_paths = {"/", "/plugin"};
  std::vector<std::string> inner_library_so = {"-lmindspore_core ", "-lmindspore_ms_backend", "-lmindspore_pynative",
                                               "-lmindspore_extension"};
  std::vector<std::string> library;
  for (const auto &item : inner_library_paths) {
    (void)library.emplace_back("-L" + lib_inner_path + item);
  }

  std::copy(inner_library_so.begin(), inner_library_so.end(), std::back_inserter(library));
  return library;
}

std::string AutoInferUtils::BuildInferCode(const std::string &source_file) {
  auto target_file = GetTargetPath(source_file);
  auto include_paths = GetIncludeOption();
  auto library_paths = GetLibraryOption();

  std::string command = "g++ -std=c++17 --shared -fPIC -D_GLIBCXX_USE_CXX11_ABI=0 ";
  for (const auto &path : include_paths) {
    command += path + " ";
  }

  command += "-Wl,-z,relro,-z,now,-z,noexecstack -Wl,--disable-new-dtags,--rpath -s ";
  for (const auto &path : library_paths) {
    command += path + " ";
  }

  command += "-o " + target_file + " " + source_file;

  MS_LOG(DEBUG) << "Build command： " << command;
  MS_VLOG(VL_CUSTOM_OP) << "Build command： " << command;

  int result = std::system(command.c_str());
  if (result != 0) {
    MS_LOG(EXCEPTION) << "Compilation failed, command: " << command;
  }

  return target_file;
}

std::vector<ms::Tensor> AutoInferUtils::CallInferCode(const std::string &filename, const ::std::string op_name,
                                                      std::vector<void *> inputs) {
  MS_LOG(DEBUG) << "Start call infer code for " << op_name;
  MS_VLOG(VL_CUSTOM_OP) << "Start call infer code for " << op_name;
  void *handle = dlopen(filename.c_str(), RTLD_LAZY | RTLD_LOCAL);
  if (!handle) {
    MS_LOG(EXCEPTION) << "For '" << op_name << "', dlopen file " << filename << "throw the error: " << dlerror();
  }
  auto infer_func = reinterpret_cast<std::add_pointer<std::vector<ms::Tensor>(std::string, std::vector<void *>)>::type>(
    dlsym(handle, kAutoInferFuncName));
  if (infer_func == nullptr) {
    MS_LOG(EXCEPTION) << "Get auto infer shape function failed.";
  }
  std::vector<ms::Tensor> ret;
  try {
    ret = infer_func(op_name, inputs);
  } catch (const std::exception &e) {
    MS_LOG(EXCEPTION) << "For " << op_name << ", AutoInfer func failed when executing defined file " << filename
                      << "! Error message is " << e.what();
  }
  MS_LOG(DEBUG) << "End";
  MS_VLOG(VL_CUSTOM_OP) << "End";
  return ret;
}

MSTensorPtr AutoInferUtils::GenerateMsTensor(const AbstractBasePtr &input_arg) {
  MS_EXCEPTION_IF_NULL(input_arg);
  MS_EXCEPTION_IF_NULL(input_arg);
  auto base_shape = input_arg->GetShape();
  MS_EXCEPTION_IF_NULL(base_shape);
  if (!base_shape->isa<abstract::TensorShape>()) {
    MS_LOG(EXCEPTION) << "Can not get tensor shape for input " << input_arg->ToString();
  }
  auto shape = base_shape->cast<abstract::TensorShapePtr>();
  MS_EXCEPTION_IF_NULL(shape);

  auto base_type = input_arg->GetType();
  MS_EXCEPTION_IF_NULL(base_type);
  if (!base_type->isa<TensorType>()) {
    MS_EXCEPTION(TypeError) << "Can not get tensor type for input " << input_arg->ToString();
  }
  auto tensor_type = base_type->cast<TensorTypePtr>();
  auto element = tensor_type->element();
  MS_EXCEPTION_IF_NULL(element);
  auto out = std::make_shared<ms::Tensor>(element->generic_type_id(), shape->shape());
  return out;
}

void AutoInferUtils::ClearData(size_t input_size) {
  data_tensor_.clear();
  data_int64_.clear();
  data_int32_.clear();
  data_bool_.clear();
  data_float_.clear();
  data_double_.clear();
  data_uint32_.clear();
  data_uint64_.clear();
  data_int64_.resize(input_size);
  data_int32_.resize(input_size);
  data_bool_.resize(input_size);
  data_float_.resize(input_size);
  data_double_.resize(input_size);
  data_uint32_.resize(input_size);
  data_uint64_.resize(input_size);
}

void AutoInferUtils::PrepareTupleInput(const AbstractBasePtr &input, std::vector<void *> *auto_infer_inputs) {
  auto type = input->GetType();
  MS_EXCEPTION_IF_NULL(type);
  auto type_id = GetTupleTypeId(type);
  switch (type_id) {
    case kNumberTypeInt64: {
      PROCESS_TUPLE_INPUT(int64_t);
      break;
    }
    case kNumberTypeInt32: {
      PROCESS_TUPLE_INPUT(int32_t);
      break;
    }
    case kNumberTypeFloat32: {
      PROCESS_TUPLE_INPUT(float);
      break;
    }
    case kNumberTypeFloat64: {
      PROCESS_TUPLE_INPUT(double);
      break;
    }
    case kNumberTypeBool: {
      PROCESS_TUPLE_INPUT(bool);
      break;
    }
    case kNumberTypeUInt32: {
      PROCESS_TUPLE_INPUT(uint32_t);
      break;
    }
    case kNumberTypeUInt64: {
      PROCESS_TUPLE_INPUT(uint64_t);
      break;
    }
    default:
      MS_LOG(EXCEPTION) << "Unsupported type:" << type->ToString();
  }
}

std::vector<void *> AutoInferUtils::PrepareInputForAutoInfer(const std::vector<AbstractBasePtr> &input_args) {
  std::vector<void *> auto_infer_inputs;
  ClearData(input_args.size());
  for (const auto &input : input_args) {
    MS_EXCEPTION_IF_NULL(input);
    auto type = input->GetType();
    MS_EXCEPTION_IF_NULL(type);
    auto type_id = type->type_id();
    switch (type_id) {
      case kObjectTypeTensorType: {
        auto ms_tensor = GenerateMsTensor(input);
        data_tensor_.emplace_back(ms_tensor);
        (void)auto_infer_inputs.emplace_back(ms_tensor.get());
        break;
      }
      case kNumberTypeInt64: {
        PROCESS_INPUT(int64_t, data_int64_);
        break;
      }
      case kNumberTypeInt32: {
        PROCESS_INPUT(int32_t, data_int32_);
        break;
      }
      case kNumberTypeFloat32: {
        PROCESS_INPUT(float, data_float_);
        break;
      }
      case kNumberTypeFloat64: {
        PROCESS_INPUT(double, data_double_);
        break;
      }
      case kNumberTypeBool: {
        PROCESS_INPUT(bool, data_bool_);
        break;
      }
      case kNumberTypeUInt32: {
        PROCESS_INPUT(uint32_t, data_uint32_);
        break;
      }
      case kNumberTypeUInt64: {
        PROCESS_INPUT(uint64_t, data_uint64_);
        break;
      }
      case kObjectTypeTuple: {
        PrepareTupleInput(input, &auto_infer_inputs);
        break;
      }
      default:
        MS_LOG(EXCEPTION) << "Unsupported type:" << type->ToString();
    }
  }
  return auto_infer_inputs;
}

std::vector<ms::Tensor> AutoInferUtils::AutoInfer(const PrimitivePtr &primitive,
                                                  const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = GetValue<std::string>(primitive->GetAttr("op_name"));
  MS_LOG(DEBUG) << "Start Infer shape and type for " << op_name;
  MS_VLOG(VL_CUSTOM_OP) << "Start Infer shape and type for " << op_name;
  auto infer_file_path = GenerateInferCode(op_name, input_args);
  auto infer_library_path = BuildInferCode(infer_file_path);
  auto inputs = PrepareInputForAutoInfer(input_args);
  std::lock_guard<std::mutex> lock(ms::graph::RunnerSetter::GetInstance().mutex_);
  ms::graph::RunnerSetter::GetInstance().SetPrim(primitive);
  auto out_tensor = AutoInferUtils::CallInferCode(infer_library_path, op_name, inputs);
  ms::graph::RunnerSetter::GetInstance().SetPrim(nullptr);
  MS_LOG(DEBUG) << "End";
  MS_VLOG(VL_CUSTOM_OP) << "End";
  return out_tensor;
}

}  // namespace ops
}  // namespace mindspore