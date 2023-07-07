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
#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_IR_FISSION_EINSUM_FISSION_HELPER_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_IR_FISSION_EINSUM_FISSION_HELPER_H_

#include <memory>
#include <string>
#include <vector>
#include <algorithm>
#include <unordered_map>
#include "include/common/utils/anfalgo.h"
#include "include/backend/optimizer/helper.h"
#include "include/backend/optimizer/optimizer.h"
#include "plugin/device/ascend/optimizer/ascend_helper.h"
#include "plugin/device/ascend/optimizer/create_node_helper.h"
#include "mindspore/core/ops/math_ops.h"
#include "mindspore/core/ops/array_ops.h"

namespace mindspore {
namespace opt {
class EinsumFissionHelper {
 public:
  EinsumFissionHelper() {
    max_rank_ = 0;
    input_shapes_.clear();
    output_shape_.clear();
    left_elements_.clear();
    element_shape_map_.clear();
    element_dim_map_.clear();
    elements_count_ = std::vector<int64_t>(kLableNum, 0);
  }

  const AnfNodePtr Run(const FuncGraphPtr &graph, const AnfNodePtr &node) {
    auto input_nodes = GetInputNodeList(graph, node);
    PraseEquation(node);
    SingleNodeProcess(graph, &input_nodes);
    return DoubleNodeProcess(graph, &input_nodes);
  }

 protected:
  int64_t CharToIndex(char cur_char) {
    if (cur_char == '.') {
      return kEllipsisVal;
    } else if (cur_char <= 'z' && cur_char >= 'a') {
      constexpr int kLowerCaseBegin = 26;
      return static_cast<int64_t>(cur_char - 'a' + kLowerCaseBegin);
    }
    return static_cast<int64_t>(cur_char - 'A');
  }

  AnfNodePtr CreateTupleGetItemNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node, size_t index) {
    MS_EXCEPTION_IF_NULL(func_graph);
    auto idx = NewValueNode(SizeToLong(index));
    MS_EXCEPTION_IF_NULL(idx);
    auto imm = std::make_shared<Int64Imm>(SizeToLong(index));
    auto abstract_scalar = std::make_shared<abstract::AbstractScalar>(imm);
    idx->set_abstract(abstract_scalar);
    auto tuple_getitem_node = func_graph->NewCNode({NewValueNode(prim::kPrimTupleGetItem), node, idx});
    MS_EXCEPTION_IF_NULL(tuple_getitem_node);
    auto input_abstract_tuple = dyn_cast<abstract::AbstractTuple>(node->abstract());
    auto tuple_getitem_abstract = input_abstract_tuple->elements()[index];
    tuple_getitem_node->set_abstract(tuple_getitem_abstract);
    return tuple_getitem_node;
  }

  AnfNodePtr CreateDiagonalNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node, ShapeVector *input_shape,
                                int64_t dim1, int64_t dim2) {
    auto diagonal_node = func_graph->NewCNode({NewValueNode(prim::kPrimDiagonal), node});
    MS_EXCEPTION_IF_NULL(diagonal_node);
    common::AnfAlgo::SetNodeAttr("offset", MakeValue((int64_t)0), diagonal_node);
    common::AnfAlgo::SetNodeAttr("dim1", MakeValue(dim1), diagonal_node);
    common::AnfAlgo::SetNodeAttr("dim2", MakeValue(dim2), diagonal_node);
    ShapeVector output_shape = *input_shape;
    (void)output_shape.erase(output_shape.begin() + dim2);
    (void)output_shape.erase(output_shape.begin() + dim1);
    int64_t dsize = std::max<int64_t>(std::min((*input_shape)[dim1], (*input_shape)[dim2]), 0);
    output_shape.emplace_back(dsize);
    auto diagonal_abs = abstract::MakeAbstractTensor(std::make_shared<abstract::Shape>(output_shape),
                                                     TypeIdToType(common::AnfAlgo::GetOutputInferDataType(node, 0)));
    MS_EXCEPTION_IF_NULL(diagonal_abs);
    diagonal_node->set_abstract(diagonal_abs);
    std::vector<std::string> diagonal_input_names{"x"};
    common::AnfAlgo::SetNodeAttr(kAttrInputNames, MakeValue(diagonal_input_names), diagonal_node);
    diagonal_node = CreateNodeHelper::CreateNodeWithCheck(diagonal_node)->cast<CNodePtr>();
    *input_shape = output_shape;
    return diagonal_node;
  }

  AnfNodePtr CreateReshapeNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node, ShapeVector *input_shape,
                               const ShapeVector &output_shape) {
    auto reshape_shape = (output_shape.empty()) ? ShapeVector{1} : output_shape;
    if (*input_shape == reshape_shape) {
      return node;
    }
    auto kernel_graph = func_graph->cast<KernelGraphPtr>();
    MS_EXCEPTION_IF_NULL(kernel_graph);
    auto shape_node = CreateTensorInput(kernel_graph, NewValueNode(reshape_shape));
    MS_EXCEPTION_IF_NULL(shape_node);
    auto reshape_node = func_graph->NewCNode({NewValueNode(prim::kPrimReshape), node, shape_node});
    MS_EXCEPTION_IF_NULL(reshape_node);
    auto reshape_abs = abstract::MakeAbstractTensor(std::make_shared<abstract::Shape>(reshape_shape),
                                                    TypeIdToType(common::AnfAlgo::GetOutputInferDataType(node, 0)));
    MS_EXCEPTION_IF_NULL(reshape_abs);
    reshape_node->set_abstract(reshape_abs);
    std::vector<std::string> reshape_input_names{"x", "shape"};
    common::AnfAlgo::SetNodeAttr(kAttrInputNames, MakeValue(reshape_input_names), reshape_node);
    reshape_node = CreateNodeHelper::CreateNodeWithCheck(reshape_node)->cast<CNodePtr>();
    *input_shape = reshape_shape;
    return reshape_node;
  }

  AnfNodePtr CreateOrUpdateReshapeNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node, ShapeVector *input_shape,
                                       const ShapeVector &output_shape) {
    if (node->isa<CNode>()) {
      auto cnode = node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(cnode);
      auto op_name = common::AnfAlgo::GetCNodeName(cnode);
      if (op_name == prim::kPrimReshape->name()) {
        auto input_node = cnode->input(kIndex1);
        *input_shape = common::AnfAlgo::GetOutputInferShape(input_node, 0);
        auto new_node = CreateReshapeNode(func_graph, input_node, input_shape, output_shape);
        auto kernel_graph = func_graph->cast<KernelGraphPtr>();
        MS_EXCEPTION_IF_NULL(kernel_graph);
        kernel_graph->ReplaceRefPair({node, 0}, {new_node, 0});
        return new_node;
      }
    }
    return CreateReshapeNode(func_graph, node, input_shape, output_shape);
  }

  AnfNodePtr CreateTransposeNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node, ShapeVector *input_shape,
                                 const std::vector<int64_t> &perm) {
    std::vector<int64_t> untrans_perm((*input_shape).size());
    std::iota(untrans_perm.begin(), untrans_perm.end(), 0);
    if (perm == untrans_perm) {
      return node;
    }
    auto kernel_graph = func_graph->cast<KernelGraphPtr>();
    MS_EXCEPTION_IF_NULL(kernel_graph);
    auto perm_node = CreateTensorInput(kernel_graph, NewValueNode(perm));
    MS_EXCEPTION_IF_NULL(perm_node);
    auto transpose_node = func_graph->NewCNode({NewValueNode(prim::kPrimTranspose), node, perm_node});
    MS_EXCEPTION_IF_NULL(transpose_node);
    ShapeVector output_shape;
    for (auto dim : perm) {
      output_shape.emplace_back((*input_shape)[dim]);
    }
    auto transpose_abs = abstract::MakeAbstractTensor(std::make_shared<abstract::Shape>(output_shape),
                                                      TypeIdToType(common::AnfAlgo::GetOutputInferDataType(node, 0)));
    transpose_node->set_abstract(transpose_abs);
    std::vector<std::string> transpose_input_names{"x", "perm"};
    common::AnfAlgo::SetNodeAttr(kAttrInputNames, MakeValue(transpose_input_names), transpose_node);
    transpose_node = CreateNodeHelper::CreateNodeWithCheck(transpose_node)->cast<CNodePtr>();
    *input_shape = output_shape;
    return transpose_node;
  }

  AnfNodePtr CreateOrUpdateTransposeNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                         ShapeVector *input_shape, const std::vector<int64_t> &perm) {
    if (node->isa<CNode>()) {
      auto cnode = node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(cnode);
      std::vector<int64_t> ori_perm;
      auto op_name = common::AnfAlgo::GetCNodeName(cnode);
      if (op_name == prim::kPrimTranspose->name()) {
        auto perm_node = cnode->input(kIndex2);
        MS_EXCEPTION_IF_NULL(perm_node);
        auto perm_value = perm_node->cast<ValueNodePtr>();
        MS_EXCEPTION_IF_NULL(perm_value);
        auto perm_tensor = perm_value->value()->cast<tensor::TensorPtr>();
        MS_EXCEPTION_IF_NULL(perm_tensor);
        ori_perm.resize(perm_tensor->DataSize(), -1);
        auto ret = memcpy_s(reinterpret_cast<int64_t *>(ori_perm.data()), ori_perm.size() * sizeof(int64_t),
                            reinterpret_cast<int64_t *>(perm_tensor->data_c()),
                            static_cast<size_t>(perm_tensor->data().nbytes()));
        MS_EXCEPTION_IF_CHECK_FAIL(ret == EOK, "For Einsum, get perm form tensor fail.");
      } else if (op_name == prim::kPrimTransposeD->name()) {
        ori_perm = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(cnode, "perm");
      }
      if (!ori_perm.empty()) {
        MS_EXCEPTION_IF_CHECK_FAIL(perm.size() == ori_perm.size(), "For Einsum, size of perm must be same.");
        std::vector<int64_t> new_perm(perm.size(), -1);
        for (size_t idx = 0; idx < perm.size(); idx++) {
          new_perm[idx] = ori_perm[perm[idx]];
        }
        auto input_node = cnode->input(kIndex1);
        *input_shape = common::AnfAlgo::GetOutputInferShape(input_node, 0);
        auto new_node = CreateTransposeNode(func_graph, input_node, input_shape, new_perm);
        auto kernel_graph = func_graph->cast<KernelGraphPtr>();
        MS_EXCEPTION_IF_NULL(kernel_graph);
        kernel_graph->ReplaceRefPair({node, 0}, {new_node, 0});
        return new_node;
      }
    }
    return CreateTransposeNode(func_graph, node, input_shape, perm);
  }

  AnfNodePtr CreateReduceSumNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node, ShapeVector *input_shape,
                                 const std::vector<int64_t> &axis, bool keep_dims, bool skip_mode = false) {
    auto kernel_graph = func_graph->cast<KernelGraphPtr>();
    MS_EXCEPTION_IF_NULL(kernel_graph);
    auto axis_node = CreateTensorInput(kernel_graph, NewValueNode(axis));
    MS_EXCEPTION_IF_NULL(axis_node);
    auto reducesum_node = func_graph->NewCNode({NewValueNode(prim::kPrimReduceSum), node, axis_node});
    MS_EXCEPTION_IF_NULL(reducesum_node);
    common::AnfAlgo::SetNodeAttr("keep_dims", MakeValue(keep_dims), reducesum_node);
    common::AnfAlgo::SetNodeAttr("skip_mode", MakeValue(skip_mode), reducesum_node);
    ShapeVector shape = *input_shape;
    int64_t axis_num = 0;
    for (size_t dim : axis) {
      if (keep_dims) {
        shape[dim] = 1;
      } else {
        shape.erase(shape.begin() + (SizeToLong(dim) - axis_num++));
      }
    }
    shape = (shape.empty()) ? ShapeVector{1} : shape;
    auto reducesum_abs = abstract::MakeAbstractTensor(std::make_shared<abstract::Shape>(shape),
                                                      TypeIdToType(common::AnfAlgo::GetOutputInferDataType(node, 0)));
    MS_EXCEPTION_IF_NULL(reducesum_abs);
    reducesum_node->set_abstract(reducesum_abs);
    *input_shape = shape;
    return reducesum_node;
  }

  AnfNodePtr CreateMulNode(const FuncGraphPtr &func_graph, const AnfNodePtr &left_node, const AnfNodePtr &right_node,
                           ShapeVector *left_shape, const ShapeVector &right_shape) {
    auto mul_node = func_graph->NewCNode({NewValueNode(prim::kPrimMul), left_node, right_node});
    MS_EXCEPTION_IF_NULL(mul_node);
    ShapeVector output_shape((*left_shape).size());
    for (size_t dim = 0; dim < (*left_shape).size(); ++dim) {
      output_shape[dim] = (*left_shape)[dim] == 1 ? right_shape[dim] : (*left_shape)[dim];
    }
    auto mul_abs = abstract::MakeAbstractTensor(std::make_shared<abstract::Shape>(output_shape),
                                                TypeIdToType(common::AnfAlgo::GetOutputInferDataType(left_node, 0)));
    MS_EXCEPTION_IF_NULL(mul_abs);
    mul_node->set_abstract(mul_abs);
    std::vector<std::string> mul_input_names{"x1", "x2"};
    common::AnfAlgo::SetNodeAttr(kAttrInputNames, MakeValue(mul_input_names), mul_node);
    mul_node = CreateNodeHelper::CreateNodeWithCheck(mul_node)->cast<CNodePtr>();
    *left_shape = output_shape;
    return mul_node;
  }

  AnfNodePtr CreateBatchMatMulNode(const FuncGraphPtr &func_graph, const AnfNodePtr &left_node,
                                   const AnfNodePtr &right_node, const ShapeVector &output_shape) {
    auto bmm_node = func_graph->NewCNode({NewValueNode(prim::kPrimBatchMatMul), left_node, right_node});
    MS_EXCEPTION_IF_NULL(bmm_node);
    common::AnfAlgo::SetNodeAttr("transpose_a", MakeValue(false), bmm_node);
    common::AnfAlgo::SetNodeAttr("transpose_b", MakeValue(false), bmm_node);
    common::AnfAlgo::SetNodeAttr("transpose_x1", MakeValue(false), bmm_node);
    common::AnfAlgo::SetNodeAttr("transpose_x2", MakeValue(false), bmm_node);
    common::AnfAlgo::SetNodeAttr("adj_x1", MakeValue(false), bmm_node);
    common::AnfAlgo::SetNodeAttr("adj_x2", MakeValue(false), bmm_node);
    auto bmm_abs = abstract::MakeAbstractTensor(std::make_shared<abstract::Shape>(output_shape),
                                                TypeIdToType(common::AnfAlgo::GetOutputInferDataType(left_node, 0)));
    MS_EXCEPTION_IF_NULL(bmm_abs);
    bmm_node->set_abstract(bmm_abs);
    std::vector<std::string> bmm_input_names{"x1", "x2"};
    common::AnfAlgo::SetNodeAttr(kAttrInputNames, MakeValue(bmm_input_names), bmm_node);
    bmm_node = CreateNodeHelper::CreateNodeWithCheck(bmm_node)->cast<CNodePtr>();
    return bmm_node;
  }

  std::vector<int64_t> GetDimCount(const size_t &max_rank, const ShapeArray &input_shapes) {
    std::vector<int64_t> dim_count(max_rank, 0);
    for (size_t idx = 0; idx < input_shapes.size(); ++idx) {
      auto input_shape = input_shapes[idx];
      for (size_t dim = 0; dim < input_shape.size(); ++dim) {
        if (input_shape[dim] != 1) {
          ++dim_count[dim];
        }
      }
    }
    return dim_count;
  }

  size_t GetTensorRank(const ShapeVector &shape) {
    size_t rank = shape.size();
    if (rank == 1 && shape[0] == 1) {
      rank = 0;
    }
    return rank;
  }

  AnfNodePtrList GetInputNodeList(const FuncGraphPtr &func_graph, const AnfNodePtr &node) {
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    AnfNodePtrList input_nodes;
    for (size_t idx = kIndex1; idx < cnode->inputs().size(); ++idx) {
      auto input_node = cnode->input(idx);
      MS_EXCEPTION_IF_NULL(input_node);
      if (input_node->isa<Parameter>() || input_node->isa<ValueNode>()) {
        input_nodes.emplace_back(input_node);
        input_shapes_.emplace_back(common::AnfAlgo::GetOutputInferShape(input_node, 0));
      } else if (input_node->isa<CNode>()) {
        size_t tuple_num = AnfUtils::GetOutputTensorNum(input_node);
        for (size_t i = 0; i < tuple_num; ++i) {
          auto split_node = CreateTupleGetItemNode(func_graph, input_node, i);
          input_nodes.emplace_back(split_node);
          input_shapes_.emplace_back(common::AnfAlgo::GetOutputInferShape(split_node, 0));
        }
      }
    }
    return input_nodes;
  }

  void ParseLeftEquation(const std::string &left_equation) {
    size_t start_pos = 0;
    size_t end_pos = 0;
    size_t shape_idx = 0;

    do {
      end_pos = left_equation.find(',', start_pos);
      const size_t sub_len = (end_pos == std::string::npos) ? end_pos : end_pos - start_pos;
      auto sub_equation = left_equation.substr(start_pos, sub_len);
      ShapeVector input_shape = input_shapes_[shape_idx];
      int64_t label_num = 0;
      int64_t start_dim = 0;
      std::vector<int64_t> elements;

      for (size_t idx = 0; idx < sub_equation.length(); ++idx) {
        auto label_idx = CharToIndex(sub_equation[idx]);
        int64_t end_dim;
        if (label_idx == kEllipsisVal) {
          idx += (kEllipsisLen - 1);
          label_num += kEllipsisLen;
          end_dim = SizeToLong(input_shape.size()) - SizeToLong(sub_equation.length()) + label_num;
        } else {
          label_num += 1;
          end_dim = start_dim + 1;
        }
        if (element_shape_map_.find(label_idx) == element_shape_map_.end()) {
          element_shape_map_[label_idx] = ShapeVector(input_shape.begin() + start_dim, input_shape.begin() + end_dim);
          elements_count_[label_idx] = 1;
          max_rank_ += (end_dim - start_dim);
        } else {
          elements_count_[label_idx] += 1;
        }
        start_dim = end_dim;
        elements.emplace_back(label_idx);
      }

      left_elements_.emplace_back(elements);
      if (LongToSize(start_dim) != input_shape.size() || LongToSize(label_num) != sub_equation.length()) {
        MS_LOG(EXCEPTION) << "For Einsum, the equation does not match inputs[" << shape_idx << "].dim(), which is "
                          << input_shape;
      }

      if (end_pos != std::string::npos) {
        start_pos = end_pos + 1;
        shape_idx += 1;
      }
    } while (end_pos != std::string::npos);

    if (left_elements_.size() != input_shapes_.size()) {
      MS_LOG(EXCEPTION) << "For Einsum, input sub-equation number is " << left_elements_.size() << ", but got "
                        << input_shapes_.size() << " input nodes.";
    }
  }

  void ParseRightEquation(const std::string &right_equation, bool arrow_exist) {
    int64_t dim_idx = 0;

    if (arrow_exist) {
      if (right_equation.length() == 0) {
        (void)output_shape_.emplace_back(1);
      } else {
        for (size_t idx = 0; idx < right_equation.length(); ++idx) {
          auto label_idx = CharToIndex(right_equation[idx]);
          element_dim_map_[label_idx] = dim_idx;
          dim_idx += element_shape_map_[label_idx].size();
          idx = (label_idx != kEllipsisVal) ? idx : idx + (kEllipsisLen - 1);
          (void)output_shape_.insert(output_shape_.end(), element_shape_map_[label_idx].begin(),
                                     element_shape_map_[label_idx].end());
        }
      }
    } else {
      if (elements_count_[kEllipsisVal] != 0) {
        element_dim_map_[kEllipsisVal] = dim_idx;
        dim_idx += element_shape_map_[kEllipsisVal].size();
        (void)output_shape_.insert(output_shape_.end(), element_shape_map_[kEllipsisVal].begin(),
                                   element_shape_map_[kEllipsisVal].end());
      }
      for (size_t label_idx = 0; label_idx < elements_count_.size(); ++label_idx) {
        if (elements_count_[label_idx] == 1) {
          element_dim_map_[label_idx] = dim_idx;
          dim_idx += element_shape_map_[label_idx].size();
          (void)output_shape_.insert(output_shape_.end(), element_shape_map_[label_idx].begin(),
                                     element_shape_map_[label_idx].end());
        }
      }
      if (output_shape_.size() == 0) {
        (void)output_shape_.emplace_back(1);
      }
    }
    for (size_t label_idx = 0; label_idx < elements_count_.size(); ++label_idx) {
      if (elements_count_[label_idx] != 0 && element_dim_map_.find(label_idx) == element_dim_map_.end()) {
        element_dim_map_[label_idx] = dim_idx++;
      }
    }
  }

  void PraseEquation(const AnfNodePtr &node) {
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    if (!common::AnfAlgo::HasNodeAttr("equation", cnode)) {
      MS_LOG(EXCEPTION) << "For Einsum, can't get attr \"equation\" from " << cnode->fullname_with_scope();
    }
    auto equation = common::AnfAlgo::GetNodeAttr<std::string>(node, "equation");
    (void)equation.erase(std::remove(equation.begin(), equation.end(), ' '), equation.end());
    const auto arrow_pos = equation.find("->");
    const auto left_equation = equation.substr(0, arrow_pos);
    ParseLeftEquation(left_equation);
    const auto right_equation =
      (arrow_pos != std::string::npos) ? equation.substr(arrow_pos + 2, equation.length() - arrow_pos - 2) : equation;
    ParseRightEquation(right_equation, arrow_pos != std::string::npos);

    auto infer_shape = common::AnfAlgo::GetOutputInferShape(node, 0);
    if (output_shape_ != infer_shape) {
      MS_LOG(EXCEPTION) << "For Einsum, output_shape is not same as infershape, expact to get " << infer_shape
                        << ", but got " << output_shape_;
    }
  }

  void SingleNodeProcess(const FuncGraphPtr &graph, AnfNodePtrList *input_nodes) {
    for (size_t idx = 0; idx < input_shapes_.size(); ++idx) {
      auto &elements = left_elements_[idx];
      auto &input_shape = input_shapes_[idx];
      auto &input_node = (*input_nodes)[idx];
      std::vector<int64_t> label_dim(kLableNum, -1);
      size_t dim = 0;
      while (dim < elements.size()) {
        auto label = elements[dim];
        if (label_dim[label] != -1) {
          input_node = CreateDiagonalNode(graph, input_node, &input_shape, label_dim[label], dim);
          (void)elements.erase(elements.begin() + dim--);
          (void)elements.erase(elements.begin() + label_dim[label]);
          elements.emplace_back(label);
          label_dim[label] = -1;
        } else {
          label_dim[label] = dim++;
        }
      }
    }
    for (size_t idx = 0; idx < input_shapes_.size(); ++idx) {
      auto &input_shape = input_shapes_[idx];
      auto &input_node = (*input_nodes)[idx];
      size_t dim = 0;
      std::vector<int64_t> trans_axis(max_rank_, -1);
      for (auto label : left_elements_[idx]) {
        if (label == kEllipsisVal) {
          auto ell_size = element_shape_map_[kEllipsisVal].size();
          auto ell_idx = element_dim_map_[kEllipsisVal];
          for (size_t i = 0; i < ell_size; ++i) {
            trans_axis[ell_idx + i] = dim++;
          }
        } else {
          trans_axis[element_dim_map_[label]] = dim++;
        }
      }
      auto reshape_shape = input_shape;
      for (auto &val : trans_axis) {
        if (val == -1) {
          reshape_shape.emplace_back(1);
          val = dim++;
        }
      }
      input_node = CreateOrUpdateReshapeNode(graph, input_node, &input_shape, reshape_shape);
      input_node = CreateOrUpdateTransposeNode(graph, input_node, &input_shape, trans_axis);
    }
  }

  ShapeVector GetBmmOutputShape(const std::vector<int64_t> &lro_dims, const std::vector<int64_t> &lo_dims,
                                const std::vector<int64_t> &sum_dims, const std::vector<int64_t> &ro_dims,
                                const ShapeVector &left_shape, const ShapeVector &right_shape) {
    ShapeVector bmmout_reshape;
    for (auto &dim : lro_dims) bmmout_reshape.emplace_back(left_shape[dim]);
    for (auto &dim : lo_dims) bmmout_reshape.emplace_back(left_shape[dim]);
    for (size_t idx = 0; idx < sum_dims.size(); ++idx) bmmout_reshape.emplace_back(1);
    for (auto &dim : ro_dims) bmmout_reshape.emplace_back(right_shape[dim]);
    return bmmout_reshape;
  }

  AnfNodePtr SumPair(const FuncGraphPtr &graph, const AnfNodePtr &left_node, const AnfNodePtr &right_node,
                     ShapeVector *left_shape, ShapeVector *right_shape, const std::vector<int64_t> &sum_dims) {
    if ((*left_shape).size() != (*right_shape).size()) {
      MS_LOG(EXCEPTION) << "For Einsum, shapes of two tensor must match when SumPair, but get " << (*left_shape)
                        << ", and " << (*right_shape);
    }
    if (sum_dims.empty()) {
      return CreateMulNode(graph, left_node, right_node, left_shape, *right_shape);
    }
    std::vector<bool> is_sum_dim((*left_shape).size(), false);
    for (size_t dim : sum_dims) {
      is_sum_dim[dim] = true;
    }
    std::vector<int64_t> lro_dims;
    std::vector<int64_t> lo_dims;
    std::vector<int64_t> ro_dims;
    int64_t lro_size = 1, lo_size = 1, ro_size = 1, sum_size = 1;
    std::vector<int64_t> l_reduce_axis;
    std::vector<int64_t> r_reduce_axis;
    for (size_t dim = 0; dim < (*left_shape).size(); ++dim) {
      bool l_exist = (*left_shape)[dim] > 1;
      bool r_exist = (*right_shape)[dim] > 1;
      if (is_sum_dim[dim]) {
        if (l_exist && r_exist) {
          MS_EXCEPTION_IF_CHECK_FAIL((*left_shape)[dim] == (*right_shape)[dim],
                                     "For Einsum, no-broadcast dimensions must match");
          sum_size *= (*left_shape)[dim];
        } else if (l_exist) {
          l_reduce_axis.emplace_back(dim);
        } else if (r_exist) {
          r_reduce_axis.emplace_back(dim);
        }
      } else if (l_exist && r_exist) {
        MS_EXCEPTION_IF_CHECK_FAIL((*left_shape)[dim] == (*right_shape)[dim],
                                   "For Einsum, no-broadcast dimensions must match");
        lro_dims.emplace_back(dim);
        lro_size *= (*left_shape)[dim];
      } else if (l_exist) {
        lo_dims.emplace_back(dim);
        lo_size *= (*left_shape)[dim];
      } else {
        ro_dims.emplace_back(dim);
        ro_size *= (*right_shape)[dim];
      }
    }
    ShapeVector bmmout_reshape = GetBmmOutputShape(lro_dims, lo_dims, sum_dims, ro_dims, *left_shape, *right_shape);

    std::vector<int64_t> l_trans_axis;
    l_trans_axis.insert(l_trans_axis.end(), lro_dims.begin(), lro_dims.end());
    l_trans_axis.insert(l_trans_axis.end(), lo_dims.begin(), lo_dims.end());
    l_trans_axis.insert(l_trans_axis.end(), sum_dims.begin(), sum_dims.end());
    l_trans_axis.insert(l_trans_axis.end(), ro_dims.begin(), ro_dims.end());

    std::vector<int64_t> r_trans_axis;
    r_trans_axis.insert(r_trans_axis.end(), lro_dims.begin(), lro_dims.end());
    r_trans_axis.insert(r_trans_axis.end(), sum_dims.begin(), sum_dims.end());
    r_trans_axis.insert(r_trans_axis.end(), ro_dims.begin(), ro_dims.end());
    r_trans_axis.insert(r_trans_axis.end(), lo_dims.begin(), lo_dims.end());

    ShapeVector left_reshape({lro_size, lo_size, sum_size});
    ShapeVector right_reshape({lro_size, sum_size, ro_size});
    ShapeVector bmmout_shape({lro_size, lo_size, ro_size});
    AnfNodePtr o_node, l_node = left_node, r_node = right_node;
    std::vector<int64_t> o_trans_axis(bmmout_reshape.size(), -1);
    size_t output_dim = 0;
    for (auto &dim : l_trans_axis) o_trans_axis[dim] = output_dim++;
    if (!l_reduce_axis.empty()) {
      l_node = CreateReduceSumNode(graph, l_node, left_shape, l_reduce_axis, true);
    }
    if (!r_reduce_axis.empty()) {
      r_node = CreateReduceSumNode(graph, r_node, right_shape, r_reduce_axis, true);
    }
    l_node = CreateOrUpdateTransposeNode(graph, l_node, left_shape, l_trans_axis);
    l_node = CreateOrUpdateReshapeNode(graph, l_node, left_shape, left_reshape);
    r_node = CreateOrUpdateTransposeNode(graph, r_node, right_shape, r_trans_axis);
    r_node = CreateOrUpdateReshapeNode(graph, r_node, right_shape, right_reshape);
    o_node = CreateBatchMatMulNode(graph, l_node, r_node, bmmout_shape);
    o_node = CreateOrUpdateReshapeNode(graph, o_node, &bmmout_shape, bmmout_reshape);
    o_node = CreateOrUpdateTransposeNode(graph, o_node, &bmmout_reshape, o_trans_axis);
    *left_shape = bmmout_reshape;

    return o_node;
  }

  AnfNodePtr DoubleNodeProcess(const FuncGraphPtr &graph, AnfNodePtrList *input_nodes) {
    auto left_node = (*input_nodes)[0];
    auto left_shape = input_shapes_[0];
    auto output_rank = GetTensorRank(output_shape_);
    auto dim_count = GetDimCount(max_rank_, input_shapes_);
    for (size_t idx = 1; idx < input_shapes_.size(); ++idx) {
      auto right_shape = input_shapes_[idx];
      auto right_node = (*input_nodes)[idx];
      std::vector<int64_t> sum_dims;
      std::vector<int64_t> l_reduce_axis;
      std::vector<int64_t> r_reduce_axis;
      for (size_t dim = output_rank; dim < max_rank_; ++dim) {
        if (left_shape[dim] != 1 && right_shape[dim] != 1) {
          if (--dim_count[dim] == 1) {
            sum_dims.emplace_back(dim);
            dim_count[dim] = 0;
          }
        } else if (dim_count[dim] == 1) {
          if (left_shape[dim] != 1) {
            l_reduce_axis.emplace_back(dim);
            dim_count[dim] = 0;
          } else if (right_shape[dim] != 1) {
            r_reduce_axis.emplace_back(dim);
            dim_count[dim] = 0;
          }
        }
      }
      if (!l_reduce_axis.empty()) {
        left_node = CreateReduceSumNode(graph, left_node, &left_shape, l_reduce_axis, true);
      }
      if (!r_reduce_axis.empty()) {
        right_node = CreateReduceSumNode(graph, right_node, &right_shape, r_reduce_axis, true);
      }
      left_node = SumPair(graph, left_node, right_node, &left_shape, &right_shape, sum_dims);
    }

    if (output_rank < max_rank_) {
      if (input_shapes_.size() > 1) {
        ShapeVector reshape(left_shape.begin(), left_shape.begin() + output_rank);
        left_node = CreateOrUpdateReshapeNode(graph, left_node, &left_shape, reshape);
      } else {
        std::vector<int64_t> reduce_axis(max_rank_ - output_rank);
        std::iota(reduce_axis.begin(), reduce_axis.end(), output_rank);
        left_node = CreateReduceSumNode(graph, left_node, &left_shape, reduce_axis, false);
      }
    }

    return left_node;
  }

 private:
  size_t max_rank_;
  ShapeArray input_shapes_;
  ShapeVector output_shape_;
  std::vector<std::vector<int64_t>> left_elements_;
  std::unordered_map<int64_t, ShapeVector> element_shape_map_;
  std::unordered_map<int64_t, int64_t> element_dim_map_;
  std::vector<int64_t> elements_count_;
  const int64_t kEllipsisVal = 52;
  const int64_t kEllipsisLen = 3;
  const size_t kLableNum = 53;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_IR_FISSION_EINSUM_FISSION_HELPER_H_
