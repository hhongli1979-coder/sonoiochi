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
#ifndef MINDSPORE_CCSRC_TRANSFORM_ACL_IR_ACL_CONVERT_H_
#define MINDSPORE_CCSRC_TRANSFORM_ACL_IR_ACL_CONVERT_H_

#include <string>
#include <vector>
#include <utility>
#include "transform/acl_ir/acl_utils.h"
#include "kernel/kernel.h"

namespace mindspore {
namespace transform {
using AddressPtr = kernel::AddressPtr;

struct TensorParams {
  TypeId data_type;
  ShapeVector ori_shape;
  ShapeVector dev_shape;
  std::string ori_format;
  std::string dev_format;
};

struct AclDumpString {
  std::string data_type;
  std::string ori_shape;
  std::string dev_shape;
  std::string ori_format;
  std::string dev_format;
};

class AclConverter {
 public:
  void ConvertToAclInput(const std::string &kernel_name, const std::map<uint32_t, tensor::TensorPtr> &host_inputs,
                         const std::vector<AddressPtr> &inputs, const std::vector<TensorParams> &input_params);
  void ConvertToAclOutput(const std::string &kernel_name, const std::vector<AddressPtr> &outputs,
                          const std::vector<TensorParams> &output_params);
  void ConvertAttrToAclInput(const mindspore::HashMap<std::string, ValuePtr> &attrs, const std::string &kernel_name,
                             std::map<uint32_t, tensor::TensorPtr> &inputs_on_host);
  void ConvertInputToAclAttr(const std::map<uint32_t, tensor::TensorPtr> &inputs, const std::string &kernel_name);
  void ConvertToAclAttr(const mindspore::HashMap<std::string, ValuePtr> &attrs, const std::string &prim_name,
                        std::vector<std::string> *ms_attr_str);
  void ConvertToAclOpType(const std::string &prim_name);
  void SetIsNeedRetrieveOutputShape(const bool is_need_retrieve_output_shape) {
    is_need_retrieve_output_shape_ = is_need_retrieve_output_shape;
  }
  std::string DebugString() const;
  static aclDataType ConvertType(TypeId type);
  void Run(void *stream_ptr);
  std::vector<std::vector<int64_t>> SyncData() { return runner_.SyncData(); }
  void Reset();

 private:
  std::pair<aclTensorDesc *, aclDataBuffer *> ConvertTensorToAclDesc(const AddressPtr &address,
                                                                     const TensorParams &params, bool is_input = true,
                                                                     tensor::TensorPtr host_tensor = nullptr);

  static aclFormat ConvertFormat(const std::string &format);
  void SetAclAttr(const std::string &attr_name, const ValuePtr &value);
  void SetListAttr(const std::string &attr_name, const ValuePtr &value);
  void SetListListAttr(const std::string &attr_name, const ValuePtr &value);

  template <typename T>
  void AclRunnerAddAttr(const std::string &attrName, T value);
  AclRunner runner_;

  std::vector<AclDumpString> input_str_;
  std::vector<AclDumpString> output_str_;
  std::vector<std::string> attr_map_str_;
  bool is_need_retrieve_output_shape_ = false;
};

using AclConverterPtr = std::shared_ptr<AclConverter>;
}  // namespace transform
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_TRANSFORM_ACL_IR_ACL_CONVERT_H_
