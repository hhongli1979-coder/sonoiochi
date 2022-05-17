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

#ifndef MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_OP_ADAPTER_BASE_H_
#define MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_OP_ADAPTER_BASE_H_

#include <string>
#include <memory>
#include <utility>
#include <vector>
#include <sstream>

#include "utils/hash_map.h"
#include "include/transform/graph_ir/util.h"
#include "ir/anf.h"
#include "ir/primitive.h"
#include "ir/value.h"

namespace mindspore {
namespace transform {
using std::dynamic_pointer_cast;
using std::static_pointer_cast;

class BaseTensorDesc {
 public:
  BaseTensorDesc() = default;
  virtual ~BaseTensorDesc() {}
};
using BaseTensorDescPtr = std::shared_ptr<BaseTensorDesc>;

template <typename TensorDesc>
class TensorDescGen : public BaseTensorDesc {
 public:
  explicit TensorDescGen(const std::shared_ptr<TensorDesc> &desc) : desc_(desc) {}
  void Set(const std::shared_ptr<TensorDesc> &desc) { desc_ = desc; }
  std::shared_ptr<TensorDesc> Get() const { return desc_; }

 private:
  std::shared_ptr<TensorDesc> desc_;
};

class BaseOp {
 public:
  BaseOp() = default;
  virtual ~BaseOp() {}
};
using BaseOpPtr = std::shared_ptr<BaseOp>;

template <typename OpType>
class OpGen : public BaseOp {
 public:
  explicit OpGen(const std::shared_ptr<OpType> &op) : op_(op) {}
  void Set(const std::shared_ptr<OpType> &op) { op_ = op; }
  std::shared_ptr<OpType> Get() const { return op_; }

 private:
  std::shared_ptr<OpType> op_;
};

class BaseGraph {
 public:
  BaseGraph() = default;
  virtual ~BaseGraph() {}
};
using BaseGraphPtr = std::shared_ptr<BaseGraph>;

template <typename GraphType>
class GraphGen : public BaseGraph {
 public:
  explicit GraphGen(const std::shared_ptr<GraphType> &graph) : graph_(graph) {}
  void Set(const std::shared_ptr<GraphType> &graph) { graph_ = graph; }
  std::shared_ptr<GraphType> Get() const { return graph_; }

 private:
  std::shared_ptr<GraphType> graph_;
};

template <typename T>
static std::shared_ptr<T> GetRealOpPtr(const BaseOpPtr &base_op) {
  MS_EXCEPTION_IF_NULL(base_op);
  auto op_gen = dynamic_pointer_cast<OpGen<T>>(base_op);
  MS_EXCEPTION_IF_NULL(op_gen);
  auto real_op = op_gen->Get();
  MS_EXCEPTION_IF_NULL(real_op);
  return real_op;
}

using AttrFunc = std::function<void(const BaseOpPtr &, const ValuePtr &)>;
using OutputFunc = std::function<OutHandler(const BaseOpPtr &)>;
using InputOpFunc = std::function<void(const BaseOpPtr &, const BaseOpPtr &)>;
using InputHandleFunc = std::function<void(const BaseOpPtr &, const OutHandler &)>;
using CreateDynInputOpFunc = std::function<void(const BaseOpPtr &, unsigned int)>;
using DynInputOpFunc = std::function<void(const BaseOpPtr &, unsigned int, const BaseOpPtr &)>;
using DynInputHandleFunc = std::function<void(const BaseOpPtr &, unsigned int, const OutHandler &)>;
using CreateDynOutputOpFunc = std::function<void(const BaseOpPtr &, unsigned int)>;
using CreateDynSubGraphFunc = std::function<void(const BaseOpPtr &, unsigned int)>;
using SubGraphFunc = std::function<void(const BaseOpPtr &, const BaseGraphPtr &)>;
using DynSubGraphFunc = std::function<void(const BaseOpPtr &, unsigned int, const BaseGraphPtr &)>;
using UpdateOutputDescFunc = std::function<void(const BaseOpPtr &, const BaseTensorDescPtr &)>;
using UpdateDynOutputDescFunc = std::function<void(const BaseOpPtr &, unsigned int, const BaseTensorDescPtr &)>;

struct AttrDesc {
  std::string name;
  AttrFunc set_attr;
};

struct InputDesc {
  std::string name;
  InputOpFunc set_op;
  InputHandleFunc set_handle;
  UpdateOutputDescFunc update_input_desc;
};

struct DynInputDesc {
  std::string name;
  CreateDynInputOpFunc create_dyn_input;
  DynInputOpFunc set_op;
  DynInputHandleFunc set_handle;
};

struct SubGraphDesc {
  std::string name;
  SubGraphFunc set_subgraph;
};

struct DynSubGraphDesc {
  std::string name;
  CreateDynSubGraphFunc create_dyn_subgraph;
  DynSubGraphFunc set_subgraph;
};

struct OutputDesc {
  std::string name;
  UpdateOutputDescFunc update_out_desc;
};

struct DynOutputDesc {
  std::string name;
  CreateDynOutputOpFunc create_dyn_output;
  UpdateDynOutputDescFunc update_dyn_output_desc;
};

using InputDescMap = mindspore::HashMap<int, InputDesc>;
using DynInputDescMap = mindspore::HashMap<int, DynInputDesc>;
using AttrDescMap = mindspore::HashMap<unsigned int, AttrDesc>;
using OutputDescMap = mindspore::HashMap<int, OutputDesc>;
using SubGraphDescMap = mindspore::HashMap<int, SubGraphDesc>;
using DynSubGraphDescMap = mindspore::HashMap<int, DynSubGraphDesc>;

class BaseOpAdapter {
 public:
  virtual ~BaseOpAdapter() {}
  virtual BaseOpPtr Generate(const AnfNodePtr &anf) = 0;
  virtual BaseOpPtr Generate(const std::string &type) { return nullptr; }
  virtual BaseOpPtr GenerateDynOutputOp(const AnfNodePtr &anf) { return nullptr; }
  virtual void SetDynamicOutputNum(const BaseOpPtr &op, size_t dyn_output_size) = 0;
  virtual int SetSubgraph(const BaseOpPtr &op, std::shared_ptr<std::vector<BaseGraphPtr>> subgraphs) = 0;
  virtual int SetSubgraph(const BaseOpPtr &op, int index,
                          const std::shared_ptr<std::vector<BaseGraphPtr>> &branches) = 0;
  virtual int SetInput(const BaseOpPtr &op, int index, const BaseOpPtr &input) = 0;
  virtual int SetInput(const BaseOpPtr &op, int index, const OutHandler &handle) = 0;
  virtual int SetInput(const BaseOpPtr &op, int index, const std::shared_ptr<std::vector<OutHandler>> &handler_vec) = 0;
  virtual int SetAttr(const BaseOpPtr &op, const std::string &attrKey, const ValuePtr &attrValue) = 0;
  virtual int SetAttr(const BaseOpPtr &op, const PrimitivePtr &prim) = 0;
  virtual int SetAttr(const BaseOpPtr &op, const AnfNodePtr &node) = 0;
  virtual mindspore::HashMap<std::string, ValuePtr> GetExtraAttr() = 0;
  template <typename T, typename _ = typename std::enable_if<!std::is_base_of<Value, T>::value>::type>
  int SetAttr(const BaseOpPtr &op, const std::string &attrKey, const std::shared_ptr<T> &attrValue) {
    return SetAttr(op, attrKey, MakeValue(attrValue));
  }
  template <typename T, typename _ = typename std::enable_if<!is_shared_ptr<T>::value>::type>
  int SetAttr(const BaseOpPtr &op, const std::string &attrKey, const T &attrValue) {
    return SetAttr(op, attrKey, MakeValue(attrValue));
  }
  virtual OutHandler GetOutput(const BaseOpPtr &op, int index) = 0;
  virtual void UpdateOutputDesc(const BaseOpPtr &op, const abstract::BaseShapePtr &shp, const TypePtr &type,
                                const AnfNodePtr &node) = 0;
  virtual const InputDescMap &GetInputMap() = 0;
  virtual const AttrDescMap &GetInputAttrMap() = 0;
  virtual const DynInputDescMap &GetDynInputMap() = 0;
  virtual const OutputDescMap &GetOutputMap() = 0;
  virtual const SubGraphDescMap &GetSubgraphMap() = 0;
  virtual const DynSubGraphDescMap &GetDynSubgraphMap() = 0;

  void AddAttrToDrawGraph(const std::string &attr_str) { attrs_vec_.push_back(attr_str); }
  const std::vector<std::string> &GetAttrsFromDrawGraph() const { return attrs_vec_; }
  void ClearAttrVect() { attrs_vec_.clear(); }

 private:
  std::vector<std::string> attrs_vec_;
};

using OpAdapterPtr = std::shared_ptr<BaseOpAdapter>;

enum AttrType {
  ATTR_INT = 0,
  ATTR_FLOAT,
  ATTR_DOUBLE,
  ATTR_STRING,
  ATTR_TENSOR,
  ATTR_BOOL,
  ATTR_LIST_INT,
  ATTR_LIST_ANY_INT,
  ATTR_ENUM
};

// declare Any type
template <typename T>
struct AnyTraits {
  using type = T;
};

template <>
struct AnyTraits<int> {
  using type = int64_t;
};

using ExtraAttr = mindspore::HashMap<std::string, ValuePtr>;
}  // namespace transform
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_OP_ADAPTER_BASE_H_
