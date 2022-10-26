/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_COMMON_GRAPH_KERNEL_BPROP_EXPANDER_BPROP_IRBUILDER_H_
#define MINDSPORE_CCSRC_COMMON_GRAPH_KERNEL_BPROP_EXPANDER_BPROP_IRBUILDER_H_

#include <memory>
#include <vector>
#include <utility>
#include <functional>

#include "expander/irbuilder.h"
#include "utils/hash_map.h"

namespace mindspore::expander::bprop {
using DoutUser = std::vector<std::pair<CNodePtr, int>>;
class BpropIRBuilder : public IRBuilder {
 public:
  using IRBuilder::IRBuilder;

  void SetDoutUserPtr(DoutUser *dout_user) { dout_user_ = dout_user; }

 protected:
  bool Prepare(const NodePtrList &inputs) override;
  void PostProcess(const NodePtrList &inputs, const NodePtr &output) override;

  NodePtr GetOutput() const {
    MS_EXCEPTION_IF_NULL(out_);
    return out_;
  }
  NodePtr GetDout() const {
    MS_EXCEPTION_IF_NULL(dout_);
    return dout_;
  }
  NodePtr GetOutput(int64_t i) const { return op->TupleGetItem(GetOutput(), i); }
  NodePtr GetDout(int64_t i) const { return op->TupleGetItem(GetDout(), i); }

  DoutUser *dout_user_{nullptr};

 private:
  // bind the out and dout from bprop inputs.
  NodePtr out_{nullptr};
  NodePtr dout_{nullptr};
};

using IRBuilderCreatorFunc = std::function<IRBuilderPtr(const ExpanderInferPtr &)>;

class BpropIRBuilderFactory {
 public:
  static BpropIRBuilderFactory &Instance() {
    static BpropIRBuilderFactory instance{};
    return instance;
  }
  const IRBuilderCreatorFunc &GetCreator(const std::string &name) { return creators()[name]; }
  void RegOp(const std::string &name, const IRBuilderCreatorFunc &func) { creators()[name] = func; }
  bool HasOp(const std::string &name) const { return creators().count(name) != 0; }

 private:
  HashMap<std::string, IRBuilderCreatorFunc> &creators() const {
    static HashMap<std::string, IRBuilderCreatorFunc> c;
    return c;
  }
};

class BpropIRBuilderRegHelper {
 public:
  BpropIRBuilderRegHelper(const std::string &name, const IRBuilderCreatorFunc &func) {
    BpropIRBuilderFactory::Instance().RegOp(name, func);
  }
};

#define JOIN(x, y) x##y
#define UNIQUE_NAME(prefix, cnt) JOIN(prefix, cnt)
#define BPROP_IRBUILDER_REGISTER(name, cls)                                 \
  const BpropIRBuilderRegHelper UNIQUE_NAME(g_bprop_expander, __COUNTER__)( \
    name,                                                                   \
    [](const ExpanderInferPtr &infer_ptr) noexcept -> IRBuilderPtr { return std::make_shared<cls>(name, infer_ptr); })
}  // namespace mindspore::expander::bprop
#endif  // MINDSPORE_CCSRC_COMMON_GRAPH_KERNEL_BPROP_EXPANDER_BPROP_IRBUILDER_H_
