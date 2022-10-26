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

#ifndef MINDSPORE_CORE_EXPANDER_EMITTER_H_
#define MINDSPORE_CORE_EXPANDER_EMITTER_H_
#include <memory>
#include <vector>
#include <string>
#include "ir/func_graph.h"
#include "ops/core_ops.h"
#include "expander/node.h"
#include "expander/expander_infer.h"

namespace mindspore {
namespace expander {
class MS_CORE_API Emitter {
 public:
  Emitter(const IRBuilder *graph, const ExpanderInferPtr &infer) : graph_(graph), infer_(infer) {
    MS_EXCEPTION_IF_NULL(graph);
    MS_EXCEPTION_IF_NULL(infer);
  }

  /// \brief Emit an operator
  NodePtr Emit(const std::string &op_name, const NodePtrList &inputs, const DAttr &attrs = {}) const;

  NodePtr MakeTuple(const NodePtrList &inputs) const { return Emit(prim::kMakeTuple, inputs); }
  NodePtr TupleGetItem(const NodePtr &input, int64_t idx) const;

  NodePtr MatMul(const NodePtr &a, const NodePtr &b, bool transpose_a = false, bool transpose_b = false) const;

  /// \brief Emit a value node
  template <typename T>
  NodePtr Value(const T &value) const {
    auto v = NewValueNode(MakeValue(value));
    auto node = NewNode(v);
    infer_->Infer(node);
    return node;
  }

  /// \brief Emit a scalar node.
  template <typename T>
  NodePtr Tensor(T data, TypeId type_id) const {
    tensor::TensorPtr tensor_ptr;
    switch (type_id) {
      case kNumberTypeBool:
        tensor_ptr = std::make_shared<tensor::Tensor>(static_cast<bool>(data), TypeIdToType(type_id));
        break;
      case kNumberTypeInt ... kNumberTypeInt64:
        tensor_ptr = std::make_shared<tensor::Tensor>(static_cast<int64_t>(data), TypeIdToType(type_id));
        break;
      case kNumberTypeUInt ... kNumberTypeUInt64:
        tensor_ptr = std::make_shared<tensor::Tensor>(static_cast<uint64_t>(data), TypeIdToType(type_id));
        break;
      case kNumberTypeFloat ... kNumberTypeFloat64:
        tensor_ptr = std::make_shared<tensor::Tensor>(static_cast<double>(data), TypeIdToType(type_id));
        break;
      default:
        MS_LOG(EXCEPTION) << "The input data type should be int, uint, float or bool, But Get :"
                          << TypeIdToString(type_id);
    }
    auto node = NewNode(NewValueNode(tensor_ptr));
    infer_->Infer(node);
    return node;
  }

  /// \brief Emit a tensor node
  NodePtr Tensor(void *data, TypeId data_type, const ShapeVector &shape, TypeId src_data_type) const {
    auto tensor_ptr = std::make_shared<tensor::Tensor>(data_type, shape, static_cast<void *>(data), src_data_type);
    auto node = NewNode(NewValueNode(tensor_ptr));
    infer_->Infer(node);
    return node;
  }

 protected:
  NodePtr NewNode(const AnfNodePtr &anfnode) const { return std::make_shared<Node>(anfnode, graph_); }
  const IRBuilder *graph_{nullptr};
  ExpanderInferPtr infer_{nullptr};
};
using EmitterPtr = std::shared_ptr<Emitter>;
}  // namespace expander
}  // namespace mindspore
#endif  // MINDSPORE_CORE_EXPANDER_EMITTER_H_
