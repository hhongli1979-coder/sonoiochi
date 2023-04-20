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

#include "transform/acl_ir/acl_utils.h"
#include "transform/acl_ir/acl_convert.h"
#include <algorithm>

namespace mindspore {
namespace transform {

void AclAttrMaker::SetAttr(const string &attr_name, const bool value, aclopAttr *attr) {
  auto ret = aclopSetAttrBool(attr, attr_name.c_str(), value);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Set node attr '" << attr_name << "' with value " << value << " failed!";
  }
}

void AclAttrMaker::SetAttr(const string &attr_name, const int64_t value, aclopAttr *attr) {
  auto ret = aclopSetAttrInt(attr, attr_name.c_str(), value);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Set node attr '" << attr_name << "' with value " << value << " failed!";
  }
}

void AclAttrMaker::SetAttr(const string &attr_name, const float value, aclopAttr *attr) {
  auto ret = aclopSetAttrFloat(attr, attr_name.c_str(), value);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Set node attr '" << attr_name << "' with value " << value << " failed!";
  }
}

void AclAttrMaker::SetAttr(const string &attr_name, const std::string &value, aclopAttr *attr) {
  auto ret = aclopSetAttrString(attr, attr_name.c_str(), value.c_str());
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Set node attr '" << attr_name << "' with value " << value << " failed!";
  }
}

void AclAttrMaker::SetAttr(const string &attr_name, const std::vector<uint8_t> &value, aclopAttr *attr) {
  auto ret = aclopSetAttrListBool(attr, attr_name.c_str(), value.size(), value.data());
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Set node attr '" << attr_name << "' with value " << value << " failed!";
  }
}

void AclAttrMaker::SetAttr(const string &attr_name, const std::vector<int64_t> &value, aclopAttr *attr) {
  auto ret = aclopSetAttrListInt(attr, attr_name.c_str(), value.size(), value.data());
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Set node attr '" << attr_name << "' with value " << value << " failed!";
  }
}

void AclAttrMaker::SetAttr(const string &attr_name, const std::vector<float> &value, aclopAttr *attr) {
  auto ret = aclopSetAttrListFloat(attr, attr_name.c_str(), value.size(), value.data());
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Set node attr '" << attr_name << "' with value " << value << " failed!";
  }
}

void AclAttrMaker::SetAttr(const string &attr_name, const std::vector<std::string> &value, aclopAttr *attr) {
  std::vector<const char *> convert_list;
  std::transform(value.begin(), value.end(), std::back_inserter(convert_list),
                 [](const std::string &s) { return s.c_str(); });
  auto ret = aclopSetAttrListString(attr, attr_name.c_str(), value.size(), convert_list.data());
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Set node attr '" << attr_name << "' with value " << value << " failed!";
  }
}

void AclAttrMaker::SetAttr(const string &attr_name, const std::vector<std::vector<int64_t>> &value, aclopAttr *attr) {
  auto list_size = value.size();
  int64_t *values[list_size];
  std::vector<int> num_values;
  for (size_t i = 0; i < list_size; i++) {
    values[i] = const_cast<int64_t *>(value[i].data());
    (void)num_values.emplace_back(SizeToInt(value[i].size()));
  }
  auto ret = aclopSetAttrListListInt(attr, attr_name.c_str(), list_size, num_values.data(), values);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Set node attr '" << attr_name << "' with value " << value << " failed!";
  }
}

void AclAttrMaker::SetAttr(const string &attr_name, const ::ge::DataType value, aclopAttr *attr) {
  auto ret =
    aclopSetAttrDataType(attr, attr_name.c_str(), AclConverter::ConvertType(TransformUtil::ConvertGeDataType(value)));
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Set node attr '" << attr_name << "' with value " << value << " failed!";
  }
}

AclRunner::~AclRunner() {
  std::for_each(acl_param_.input_desc.begin(), acl_param_.input_desc.end(), aclDestroyTensorDesc);
  std::for_each(acl_param_.output_desc.begin(), acl_param_.output_desc.end(), aclDestroyTensorDesc);
  std::for_each(acl_param_.input_buffer.begin(), acl_param_.input_buffer.end(), aclDestroyDataBuffer);
  std::for_each(acl_param_.output_buffer.begin(), acl_param_.output_buffer.end(), aclDestroyDataBuffer);
  if (acl_param_.attr != nullptr) {
    aclopDestroyAttr(acl_param_.attr);
    acl_param_.attr = nullptr;
  }

  acl_param_.input_desc.clear();
  acl_param_.input_buffer.clear();

  acl_param_.output_desc.clear();
  acl_param_.output_buffer.clear();

  op_type_ = "";
}

void AclRunner::Run(void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  auto set_compile_flag = ACL_SUCCESS;
  if (is_dynamic_) {
    set_compile_flag = aclopSetCompileFlag(ACL_OP_COMPILE_FUZZ);
  } else {
    set_compile_flag = aclopSetCompileFlag(ACL_OP_COMPILE_DEFAULT);
  }
  if (set_compile_flag != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Acl set compile mode failed! op_name is " << op_type_ << " and error flag is "
                      << set_compile_flag;
  }

  // TODO(XXX): INFO for debug.
  MS_LOG(INFO) << "Start aclopCompileAndExecute of op_type: " << op_type_;
  bool ret = aclopCompileAndExecute(
    const_cast<char *>(op_type_.c_str()), acl_param_.input_desc.size(), acl_param_.input_desc.data(),
    acl_param_.input_buffer.data(), acl_param_.output_desc.size(), acl_param_.output_desc.data(),
    acl_param_.output_buffer.data(), acl_param_.attr, ACL_ENGINE_SYS, ACL_COMPILE_SYS, nullptr, stream_ptr);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Acl compile and execute failed, op_type_:" << op_type_;
  }

  MS_LOG(INFO) << "Success launch of op_type_: " << op_type_;
}
}  // namespace transform
}  // namespace mindspore
