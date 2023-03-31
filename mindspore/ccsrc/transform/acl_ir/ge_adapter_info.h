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

#ifndef MINDSPORE_CCSRC_TRANSFORM_ACL_IR_GE_ADAPTER_INFO_H_
#define MINDSPORE_CCSRC_TRANSFORM_ACL_IR_GE_ADAPTER_INFO_H_

#include <map>
#include <string>
#include <memory>
#include <vector>
#include "ir/anf.h"
#include "ir/tensor.h"
#include "utils/hash_map.h"
#include "include/transform/graph_ir/types.h"
#include "transform/graph_ir/op_adapter_base.h"

namespace mindspore {
namespace transform {
using ShapeVector = std::vector<int64_t>;
using TensorPtr = mindspore::tensor::TensorPtr;

struct GeTensorInfo {
  std::string op_type;
  std::map<std::string, ValuePtr> attr_value;
  mindspore::HashMap<std::string, std::string> attr_input_map;
  std::map<int, std::string> input_names;
  std::map<int, std::string> output_names;
  std::map<int, std::string> dyn_input_names;
  std::map<int, std::string> dyn_output_names;
};

class GeAdapterInfo {
 public:
  explicit GeAdapterInfo(const OpAdapterPtr &adpt) : adapter_(adpt) {}
  ~GeAdapterInfo() = default;

  void InitInfo(const AnfNodePtr &node);
  const std::string &op_type() const { return info_.op_type; }
  const std::map<std::string, ValuePtr> &attr_value() const { return info_.attr_value; }

 private:
  void GetAttrAndValue(const AnfNodePtr &node);
  void GetOpType();
  void GetNeedAddInput();
  bool IsDynamicInput(size_t idx);
  void GetAclInputNames();
  void GetAclOutputNames();
  void GetAclDynamicInputNames();
  void GetAclDynamicOutputNames();

  OpAdapterPtr adapter_{nullptr};
  GeTensorInfo info_;
};

using GeAdapterInfoPtr = std::shared_ptr<GeAdapterInfo>;

class GeAdapterManager {
 public:
  static GeAdapterManager &GetInstance();
  GeAdapterInfoPtr GetInfo(const AnfNodePtr &node, bool is_training);

 private:
  GeAdapterManager() = default;
  ~GeAdapterManager() = default;
  mindspore::HashMap<AnfNodePtr, GeAdapterInfoPtr> op_cache_;
};
}  // namespace transform
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_TRANSFORM_ACL_IR_GE_ADAPTER_INFO_H_
