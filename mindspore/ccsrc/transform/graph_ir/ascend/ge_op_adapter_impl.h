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

#ifndef MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_ASCEND_GE_OP_ADAPTER_IMPL_H_
#define MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_ASCEND_GE_OP_ADAPTER_IMPL_H_

#include <memory>
#include <vector>
#include <string>

#include "transform/graph_ir/op_adapter.h"
#include "utils/hash_map.h"
#include "transform/graph_ir/ascend/op_adapter_util.h"
#include "include/common/utils/utils.h"
#include "graph/operator_reg.h"
#include "external/ge/ge_api.h"
#include "graph/tensor.h"

namespace ge {
class CustomOperator : public Operator {
 public:
  CustomOperator(const string &name, const string &type) : Operator(name, type) {}
  ~CustomOperator() override{};
  void CustomInputRegister(const string &name) { Operator::InputRegister(name); }
  void CustomOutputRegister(const string &name) { Operator::OutputRegister(name); }
  void CustomInferFuncRegister(const std::function<graphStatus(Operator &)> &func) {
    Operator::InferFuncRegister(func);
  }
};
}  // namespace ge

namespace mindspore {
namespace transform {
using ge::CustomOperator;
using ge::Operator;
using OperatorPtr = std::shared_ptr<Operator>;
using CusOperatorPtr = std::shared_ptr<CustomOperator>;

class GeOpAdapterImpl : public OpAdapterImpl {
 public:
  GeOpAdapterImpl(const mindspore::HashMap<int, InputDesc> &input_map,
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
      : OpAdapterImpl(input_map, dyn_input_map, output_map, dyn_output_map, subgraph_map, dyn_subgraph_map, attr_map,
                      enum_map, input_attr_map, cus_input_map, cus_output_map, extra_attr, name_counts, adpt) {}
  ~GeOpAdapterImpl() override {}
  bool IsCustomOp(const BaseOpPtr &op);
  Status GenerateCustomOpInputMap(const BaseOpPtr &op, const PrimitivePtr &prim);
  Status GenerateCustomOpOutputMap(const BaseOpPtr &op, const PrimitivePtr &prim);
  BaseOpPtr GenerateCustomOp(const AnfNodePtr anf);
  Status SetCustomOpInput(const BaseOpPtr &op, int index, const BaseOpPtr &input);
  Status SetNormalOpInput(const BaseOpPtr &op, int index, const BaseOpPtr &input);
  Status SetCustomOpInput(const BaseOpPtr &op, int index, const OutHandler &handle);
  Status SetNormalOpInput(const BaseOpPtr &op, int index, const OutHandler &handle);
  int SetInput(const BaseOpPtr &op, int index, const BaseOpPtr &input);
  int SetInput(const BaseOpPtr &op, int index, const OutHandler &handle);
  int SetInput(const BaseOpPtr &op, int index, const std::shared_ptr<std::vector<OutHandler>> &handler_vec);
  OutHandler GetOutput(const BaseOpPtr &op, int index);
  OutHandler GetCustomOutput(const BaseOpPtr &op, int index);
  OutHandler GetNormalOutput(const BaseOpPtr &op, int index);
  Status UpdateSingleOutputDesc(const BaseOpPtr &op, const abstract::BaseShapePtr &shp, const TypePtr &type,
                                const std::string &format);
  size_t GetCustomOpOutputSize(const BaseOpPtr &cus_op);
  BaseTensorDescPtr CreateOutputDesc(const abstract::ShapePtr &shape_ptr, const TypePtr &type,
                                     const std::string &format);
  Status UpdateMultiOutputDesc(const BaseOpPtr &op, const abstract::BaseShapePtr &shp, const TypePtr &type,
                               const std::string &format);
  BaseTensorDescPtr CreateNodeDesc(const AnfNodePtr &node, const std::string &format);
  void UpdateNormalOpInputDesc(const BaseOpPtr &op, const AnfNodePtr &node, const std::string format);
  void UpdateCustomOpInputDesc(const BaseOpPtr &op, const AnfNodePtr &node, const std::string format);
  void UpdateInputDesc(const BaseOpPtr &op, const AnfNodePtr &node);
  void UpdateOutputDesc(const BaseOpPtr &op, const abstract::BaseShapePtr &shp, const TypePtr &type,
                        const AnfNodePtr &node);
  int SetCustomOpAttr(const BaseOpPtr &op, const PrimitivePtr &prim);
};
}  // namespace transform
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_ASCEND_GE_OP_ADAPTER_IMPL_H_
