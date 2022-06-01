/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_OP_ADAPTER_H_
#define MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_OP_ADAPTER_H_

#include <memory>
#include <vector>
#include <string>

#include "utils/hash_map.h"
#include "transform/graph_ir/op_adapter_util.h"
#include "transform/graph_ir/op_adapter_base.h"
#include "include/common/utils/utils.h"

namespace mindspore {
namespace transform {
class OpAdapterImpl {
 public:
  OpAdapterImpl(const mindspore::HashMap<int, InputDesc> &input_map,
                const mindspore::HashMap<int, DynInputDesc> &dyn_input_map,
                const mindspore::HashMap<int, OutputDesc> &output_map,
                const mindspore::HashMap<int, DynOutputDesc> &dyn_output_map,
                const mindspore::HashMap<int, SubGraphDesc> &subgraph_map,
                const mindspore::HashMap<int, DynSubGraphDesc> &dyn_subgraph_map,
                const mindspore::HashMap<std::string, AttrDesc> &attr_map,
                const mindspore::HashMap<std::string, int> &enum_map,
                const mindspore::HashMap<unsigned int, AttrDesc> &input_attr_map,
                mindspore::HashMap<std::string, mindspore::HashMap<int, std::string>> *cus_input_map,
                mindspore::HashMap<std::string, mindspore::HashMap<int, std::string>> *cus_output_map,
                mindspore::HashMap<std::string, ValuePtr> *extra_attr,
                mindspore::HashMap<std::string, int> *name_counts, BaseOpAdapter *adpt)
      : input_map_(input_map),
        dyn_input_map_(dyn_input_map),
        output_map_(output_map),
        dyn_output_map_(dyn_output_map),
        subgraph_map_(subgraph_map),
        dyn_subgraph_map_(dyn_subgraph_map),
        attr_map_(attr_map),
        enum_map_(enum_map),
        input_attr_map_(input_attr_map),
        cus_input_map_(cus_input_map),
        cus_output_map_(cus_output_map),
        extra_attr_(extra_attr),
        name_counts_(name_counts),
        adpt_(adpt) {
    MS_EXCEPTION_IF_NULL(cus_input_map_);
    MS_EXCEPTION_IF_NULL(cus_output_map_);
    MS_EXCEPTION_IF_NULL(extra_attr_);
    MS_EXCEPTION_IF_NULL(name_counts_);
    MS_EXCEPTION_IF_NULL(adpt_);
  }
  virtual ~OpAdapterImpl() {}
  bool IsCustomOp(const BaseOpPtr &op);
  Status GenerateCustomOpInputMap(const BaseOpPtr &op, const PrimitivePtr &prim);
  Status GenerateCustomOpOutputMap(const BaseOpPtr &op, const PrimitivePtr &prim);
  BaseOpPtr GenerateCustomOp(const AnfNodePtr anf);
  std::string GetCustomOpType(const PrimitivePtr &prim) const;
  Status SetOpSubgraphFunc(const BaseOpPtr &op, int index, const std::shared_ptr<std::vector<BaseGraphPtr>> &branches);
  Status SetOpSubgraphFunc(const BaseOpPtr &op, const std::shared_ptr<std::vector<BaseGraphPtr>> &branches);
  Status SetCustomOpInput(const BaseOpPtr &op, int index, const BaseOpPtr &input);
  Status SetNormalOpInput(const BaseOpPtr &op, int index, const BaseOpPtr &input);
  Status SetCustomOpInput(const BaseOpPtr &op, int index, const OutHandler &handle);
  Status SetNormalOpInput(const BaseOpPtr &op, int index, const OutHandler &handle);
  OutHandler GetOutput(const BaseOpPtr &op, int index);
  OutHandler GetCustomOutput(const BaseOpPtr &op, int index);
  OutHandler GetNormalOutput(const BaseOpPtr &op, int index);
  Status UpdateSingleOutputDesc(const BaseOpPtr &op, const abstract::BaseShapePtr &shp, const TypePtr &type,
                                const std::string &format);

  size_t GetCustomOpOutputSize(const BaseOpPtr &cus_op);
  std::shared_ptr<BaseTensorDesc> CreateOutputDesc(const abstract::ShapePtr &shape_ptr, const TypePtr &type,
                                                   const std::string &format);

  Status UpdateMultiOutputDesc(const BaseOpPtr &op, const abstract::BaseShapePtr &shp, const TypePtr &type,
                               const std::string &format);
  std::shared_ptr<BaseTensorDesc> CreateNodeDesc(const AnfNodePtr &node, const std::string &format);
  void UpdateNormalOpInputDesc(const BaseOpPtr &op, const AnfNodePtr &node, const std::string format);
  void UpdateCustomOpInputDesc(const BaseOpPtr &op, const AnfNodePtr &node, const std::string format);
  void UpdateInputDesc(const BaseOpPtr &op, const AnfNodePtr &node);
  void UpdateOutputDesc(const BaseOpPtr &op, const abstract::BaseShapePtr &shp, const TypePtr &type,
                        const AnfNodePtr &node);
  int SetInput(const BaseOpPtr &op, int index, const BaseOpPtr &input);
  int SetInput(const BaseOpPtr &op, int index, const OutHandler &handle);
  int SetInput(const BaseOpPtr &op, int index, const std::shared_ptr<std::vector<OutHandler>> &handler_vec);
  int SetCustomOpAttr(const BaseOpPtr &op, const PrimitivePtr &prim);
  int SetNormalOpAttr(const BaseOpPtr &op, const PrimitivePtr &prim);
  int SetAttr(const BaseOpPtr &op, const std::string &attr_key, const ValuePtr &attr_value);
  int SetAttr(const BaseOpPtr &op, const PrimitivePtr &prim);
  int SetAttr(const BaseOpPtr &op, const AnfNodePtr &node);

 protected:
  const mindspore::HashMap<int, InputDesc> &input_map_;
  const mindspore::HashMap<int, DynInputDesc> &dyn_input_map_;
  const mindspore::HashMap<int, OutputDesc> &output_map_;
  const mindspore::HashMap<int, DynOutputDesc> &dyn_output_map_;
  const mindspore::HashMap<int, SubGraphDesc> &subgraph_map_;
  const mindspore::HashMap<int, DynSubGraphDesc> &dyn_subgraph_map_;
  const mindspore::HashMap<std::string, AttrDesc> &attr_map_;
  const mindspore::HashMap<std::string, int> &enum_map_;
  const mindspore::HashMap<unsigned int, AttrDesc> &input_attr_map_;
  mindspore::HashMap<std::string, mindspore::HashMap<int, std::string>> *const cus_input_map_;
  mindspore::HashMap<std::string, mindspore::HashMap<int, std::string>> *const cus_output_map_;
  mindspore::HashMap<std::string, ValuePtr> *const extra_attr_;
  mindspore::HashMap<std::string, int> *const name_counts_;
  BaseOpAdapter *const adpt_;
};

/*
 * K: all op's base class. if op has not base class, K is real op class
 * L: real op class
 * U: op adapter impl for different chip
 * */
template <typename K, typename T, typename U>
class OpAdapter : public BaseOpAdapter {
 public:
  using OpBaseType = K;
  using OpType = T;
  using OpAdapterImpl = U;
  OpAdapter()
      : impl_(std::make_shared<OpAdapterImpl>(input_map_, dyn_input_map_, output_map_, dyn_output_map_, subgraph_map_,
                                              dyn_subgraph_map_, attr_map_, enum_map_, input_attr_map_, &cus_input_map_,
                                              &cus_output_map_, &extra_attr_, &name_counts_, this)) {
    MS_EXCEPTION_IF_NULL(impl_);
  }
  explicit OpAdapter(const ExtraAttr &extra_attr)
      : extra_attr_(extra_attr),
        impl_(std::make_shared<OpAdapterImpl>(input_map_, dyn_input_map_, output_map_, dyn_output_map_, subgraph_map_,
                                              dyn_subgraph_map_, attr_map_, enum_map_, input_attr_map_, &cus_input_map_,
                                              &cus_output_map_, &extra_attr_, &name_counts_, this)) {
    MS_EXCEPTION_IF_NULL(impl_);
  }
  ~OpAdapter() override {}

  bool IsCustomOp(const BaseOpPtr &op) { return impl_->IsCustomOp(op); }

  Status GenerateCustomOpInputMap(const BaseOpPtr &op, const PrimitivePtr &prim) {
    return impl_->GenerateCustomOpInputMap(op, prim);
  }

  Status GenerateCustomOpOutputMap(const BaseOpPtr &op, const PrimitivePtr &prim) {
    return impl_->GenerateCustomOpOutputMap(op, prim);
  }

  BaseOpPtr GenerateCustomOp(const AnfNodePtr anf) { return impl_->GenerateCustomOp(anf); }

  BaseOpPtr GenerateNormalOp(const AnfNodePtr &anf) {
    std::shared_ptr<OpType> op_impl = nullptr;
    string name = "";
    if (anf != nullptr && anf->fullname_with_scope() != "") {
      name = anf->fullname_with_scope();
      MS_LOG(DEBUG) << name;
      string user_data_key = "subgraph_node";
      if (anf->has_user_data(user_data_key) && *(anf->user_data<bool>(user_data_key))) {
        auto norm_name = TransformUtilBase::NormOpName(name);
        if (norm_name != name) {
          MS_LOG(DEBUG) << "normalize anf name : " << name << " to operator name : " << norm_name;
        }
        name = norm_name;
      }
      op_impl = std::make_shared<OpType>(name);
    } else {
      MS_LOG(DEBUG) << "no fullname_with_scope";
      op_impl = std::make_shared<OpType>();
    }

    BaseOpPtr op = std::make_shared<OpGen<OpBaseType>>(op_impl);

    // set dynamic output num if op use DYNAMIC_OUTPUT
    if ((op_impl != nullptr) && (!dyn_output_map_.empty()) && (anf != nullptr)) {
      TypePtr type = anf->Type();
      if (type == nullptr) {
        MS_LOG(EXCEPTION) << "Dynamic output node: " << name << "'s Type is a nullptr!";
      }
      size_t num = type->isa<Tuple>() ? (type->cast<std::shared_ptr<Tuple>>()->size()) : 1;
      MS_LOG(INFO) << "create_dyn_output for node:" << anf->ToString() << ", type:" << type->ToString()
                   << ", num:" << num;
      dyn_output_map_.begin()->second.create_dyn_output(op, static_cast<unsigned int>(num));
    }
    return op;
  }

  BaseOpPtr GenerateDynamicOutputOp(const AnfNodePtr &anf) {
    std::shared_ptr<OpType> op_impl = nullptr;
    BaseOpPtr op = nullptr;
    if (anf != nullptr && anf->fullname_with_scope() != "") {
      MS_LOG(DEBUG) << anf->fullname_with_scope();
      op_impl = std::make_shared<OpType>(anf->fullname_with_scope());
    } else {
      MS_LOG(DEBUG) << "no fullname_with_scope";
      op_impl = std::make_shared<OpType>();
    }
    return std::make_shared<OpGen<OpBaseType>>(op_impl);
  }

  void SetDynamicOutputNum(const BaseOpPtr &op, size_t dyn_output_size) override {
    // set dynamic output num if op use DYNAMIC_OUTPUT
    if ((op != nullptr) && (!dyn_output_map_.empty())) {
      dyn_output_map_.begin()->second.create_dyn_output(op, static_cast<unsigned int>(dyn_output_size));
    }
  }

  BaseOpPtr Generate(const AnfNodePtr &anf) override {
    BaseOpPtr op = nullptr;
    if (IsCustomCNode(anf)) {
      op = GenerateCustomOp(anf);
    } else {
      op = GenerateNormalOp(anf);
    }
    if (op == nullptr) {
      MS_LOG(EXCEPTION) << "Can not generate op for " << anf->fullname_with_scope();
    }
    return op;
  }

  BaseOpPtr Generate(const std::string &op_name) override {
    auto op = std::make_shared<OpType>(op_name);
    return std::make_shared<OpGen<OpBaseType>>(op);
  }

  BaseOpPtr GenerateDynOutputOp(const AnfNodePtr &anf) override {
    BaseOpPtr op = nullptr;
    op = GenerateDynamicOutputOp(anf);
    if (op == nullptr) {
      MS_LOG(EXCEPTION) << "Can not generate op for " << anf->fullname_with_scope();
    }
    return op;
  }

  const mindspore::HashMap<int, InputDesc> &GetInputMap() override { return input_map_; }
  const mindspore::HashMap<unsigned int, AttrDesc> &GetInputAttrMap() override { return input_attr_map_; }
  const mindspore::HashMap<int, DynInputDesc> &GetDynInputMap() override { return dyn_input_map_; }
  const mindspore::HashMap<int, SubGraphDesc> &GetSubgraphMap() override { return subgraph_map_; }
  const mindspore::HashMap<int, OutputDesc> &GetOutputMap() override { return output_map_; }
  const mindspore::HashMap<int, DynSubGraphDesc> &GetDynSubgraphMap() override { return dyn_subgraph_map_; }

  Status SetOpSubgraphFunc(const BaseOpPtr &op, std::shared_ptr<std::vector<BaseGraphPtr>> subgraphs) {
    return impl_->SetOpSubgraphFunc(op, subgraphs);
  }

  int SetSubgraph(const BaseOpPtr &op, std::shared_ptr<std::vector<BaseGraphPtr>> subgraphs) override {
    return static_cast<int>(SetOpSubgraphFunc(op, subgraphs));
  }

  Status SetOpSubgraphFunc(const BaseOpPtr &op, int index, const std::shared_ptr<std::vector<BaseGraphPtr>> &branches) {
    return impl_->SetOpSubgraphFunc(op, index, branches);
  }

  int SetSubgraph(const BaseOpPtr &op, int index, const std::shared_ptr<std::vector<BaseGraphPtr>> &branches) override {
    return static_cast<int>(SetOpSubgraphFunc(op, index, branches));
  }

  Status SetCustomOpInput(const BaseOpPtr &op, int index, const BaseOpPtr &input) {
    return impl_->SetCustomOpInput(op, index, input);
  }

  Status SetNormalOpInput(const BaseOpPtr &op, int index, const BaseOpPtr &input) {
    return impl_->SetNormalOpInput(op, index, input);
  }

  Status SetCustomOpInput(const BaseOpPtr &op, int index, const OutHandler &handle) {
    return impl_->SetCustomOpInput(op, index, handle);
  }

  Status SetNormalOpInput(const BaseOpPtr &op, int index, const OutHandler &handle) {
    return impl_->SetNormalOpInput(op, index, handle);
  }

  int SetInput(const BaseOpPtr &op, int index, const BaseOpPtr &input) override {
    return impl_->SetInput(op, index, input);
  }

  int SetInput(const BaseOpPtr &op, int index, const OutHandler &handle) override {
    return impl_->SetInput(op, index, handle);
  }

  int SetInput(const BaseOpPtr &op, int index, const std::shared_ptr<std::vector<OutHandler>> &handler_vec) override {
    return impl_->SetInput(op, index, handler_vec);
  }

  OutHandler GetOutput(const BaseOpPtr &op, int index) override { return impl_->GetOutput(op, index); }

  OutHandler GetCustomOutput(const BaseOpPtr &op, int index) { return impl_->GetCustomOutput(op, index); }

  OutHandler GetNormalOutput(const BaseOpPtr &op, int index) { return impl_->GetNormalOutput(op, index); }

  Status UpdateSingleOutputDesc(const BaseOpPtr &op, const abstract::BaseShapePtr &shp, const TypePtr &type,
                                const std::string &format) {
    return impl_->UpdateSingleOutputDesc(op, shp, type, format);
  }

  size_t GetCustomOpOutputSize(const BaseOpPtr &cus_op) { return impl_->GetCustomOpOutputSize(cus_op); }

  std::shared_ptr<BaseTensorDesc> CreateOutputDesc(const abstract::ShapePtr &shape_ptr, const TypePtr &type,
                                                   const std::string &format) {
    return impl_->CreateOutputDesc(shape_ptr, type, format);
  }

  Status UpdateMultiOutputDesc(const BaseOpPtr &op, const abstract::BaseShapePtr &shp, const TypePtr &type,
                               const std::string &format) {
    return impl_->UpdateMultiOutputDesc(op, shp, type, format);
  }

  BaseTensorDescPtr CreateNodeDesc(const AnfNodePtr &node, const std::string &format) {
    return impl_->CreateNodeDesc(node, format);
  }

  void UpdateNormalOpInputDesc(const BaseOpPtr &op, const AnfNodePtr node, const std::string format) {
    return impl_->UpdateNormalOpInputDesc(op, node, format);
  }

  void UpdateCustomOpInputDesc(const BaseOpPtr &op, const AnfNodePtr &node, const std::string format) {
    return impl_->UpdateCustomOpInputDesc(op, node, format);
  }

  void UpdateInputDesc(const BaseOpPtr &op, const AnfNodePtr &node) { impl_->UpdateInputDesc(op, node); }

  void UpdateOutputDesc(const BaseOpPtr &op, const abstract::BaseShapePtr &shp, const TypePtr &type,
                        const AnfNodePtr &node) override {
    impl_->UpdateOutputDesc(op, shp, type, node);
  }

  int SetCustomOpAttr(const BaseOpPtr &op, const PrimitivePtr &prim) { return impl_->SetCustomOpAttr(op, prim); }

  int SetNormalOpAttr(const BaseOpPtr &op, const PrimitivePtr &prim) { return impl_->SetNormalOpAttr(op, prim); }

  int SetAttr(const BaseOpPtr &op, const std::string &attrKey, const ValuePtr &attrValue) override {
    return impl_->SetAttr(op, attrKey, attrValue);
  }

  int SetAttr(const BaseOpPtr &op, const PrimitivePtr &prim) override { return impl_->SetAttr(op, prim); }

  int SetAttr(const BaseOpPtr &op, const AnfNodePtr &node) override { return impl_->SetAttr(op, node); }

  mindspore::HashMap<std::string, ValuePtr> GetExtraAttr() override { return extra_attr_; }

 private:
  static const mindspore::HashMap<int, InputDesc> input_map_;
  static const mindspore::HashMap<int, DynInputDesc> dyn_input_map_;
  static const mindspore::HashMap<int, OutputDesc> output_map_;
  static const mindspore::HashMap<int, DynOutputDesc> dyn_output_map_;
  static const mindspore::HashMap<int, SubGraphDesc> subgraph_map_;
  static const mindspore::HashMap<int, DynSubGraphDesc> dyn_subgraph_map_;
  static const mindspore::HashMap<std::string, AttrDesc> attr_map_;
  static const mindspore::HashMap<std::string, int> enum_map_;
  // convert input from anf graph to Attr in Operators
  static const mindspore::HashMap<unsigned int, AttrDesc> input_attr_map_;
  static mindspore::HashMap<std::string, mindspore::HashMap<int, std::string>> cus_input_map_;
  static mindspore::HashMap<std::string, mindspore::HashMap<int, std::string>> cus_output_map_;
  mindspore::HashMap<std::string, ValuePtr> extra_attr_;
  mindspore::HashMap<std::string, int> name_counts_;
  const std::shared_ptr<OpAdapterImpl> impl_;
};

template <typename K, typename T, typename U>
const mindspore::HashMap<int, InputDesc> OpAdapter<K, T, U>::input_map_;
template <typename K, typename T, typename U>
const mindspore::HashMap<int, DynInputDesc> OpAdapter<K, T, U>::dyn_input_map_;
template <typename K, typename T, typename U>
const mindspore::HashMap<int, OutputDesc> OpAdapter<K, T, U>::output_map_;
template <typename K, typename T, typename U>
const mindspore::HashMap<int, DynOutputDesc> OpAdapter<K, T, U>::dyn_output_map_;
template <typename K, typename T, typename U>
const mindspore::HashMap<int, SubGraphDesc> OpAdapter<K, T, U>::subgraph_map_;
template <typename K, typename T, typename U>
const mindspore::HashMap<int, DynSubGraphDesc> OpAdapter<K, T, U>::dyn_subgraph_map_;
template <typename K, typename T, typename U>
const mindspore::HashMap<std::string, AttrDesc> OpAdapter<K, T, U>::attr_map_;
template <typename K, typename T, typename U>
const mindspore::HashMap<std::string, int> OpAdapter<K, T, U>::enum_map_;
template <typename K, typename T, typename U>
const mindspore::HashMap<unsigned int, AttrDesc> OpAdapter<K, T, U>::input_attr_map_;
template <typename K, typename T, typename U>
mindspore::HashMap<std::string, mindspore::HashMap<int, std::string>> OpAdapter<K, T, U>::cus_input_map_;
template <typename K, typename T, typename U>
mindspore::HashMap<std::string, mindspore::HashMap<int, std::string>> OpAdapter<K, T, U>::cus_output_map_;
// specialization for method
}  // namespace transform
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_OP_ADAPTER_H_
