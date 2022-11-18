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
#include "pipeline/pynative/dynamic_shape.h"
#include <utility>
#include <algorithm>
#include "pipeline/pynative/pynative_utils.h"
#include "include/common/utils/convert_utils_py.h"

namespace mindspore {
namespace pynative {
const char kSensInfo[] = "SensInfo";

abstract::ShapePtr DynamicShape::GetShapeFromAbstract(const abstract::AbstractBasePtr &abs) const {
  MS_EXCEPTION_IF_NULL(abs);
  if (abs->isa<abstract::AbstractSequence>()) {
    MS_LOG(EXCEPTION) << "Get tuple or list abs";
  }
  const auto &base_shape = abs->BuildShape();
  MS_EXCEPTION_IF_NULL(base_shape);
  const auto &shape = base_shape->cast<abstract::ShapePtr>();
  MS_EXCEPTION_IF_NULL(shape);
  return shape;
}

TopCellInfoPtr DynamicShape::ChangeTopCellToDynamicShapeBySetInputs(const TopCellInfoPtr &top_cell,
                                                                    const std::vector<ShapeVector> &new_args_shape,
                                                                    const py::object &cell) {
  MS_EXCEPTION_IF_NULL(top_cell);
  // Change args shape
  const auto it = feed_dynamic_input_.find(PyNativeAlgo::PyParser::GetIdByPyObj(cell));
  if (it == feed_dynamic_input_.end()) {
    return nullptr;
  }
  for (size_t i = 0; i < new_args_shape.size(); ++i) {
    top_cell->cell_self_info()->args_shape[i] = std::make_shared<abstract::Shape>(new_args_shape[i]);
    const auto &arg_id = top_cell->cell_self_info()->args_id[i];
    it->second.at(i)->set_shape(top_cell->cell_self_info()->args_shape[i]);
    MS_LOG(DEBUG) << "Change cur top cell arg " << i << ", id " << arg_id
                  << ", dynamic abs: " << it->second.at(i)->ToString();
    PyNativeAlgo::Common::GetPyNativeExecutor()->forward_executor()->SetNodeAbsMapById(arg_id, it->second.at(i));
  }
  top_cell->ChangeTopCellInfo(new_args_shape.size());
  return top_cell;
}

TopCellInfoPtr DynamicShape::ChangeTopCellToDynamicShapeByAuto(const TopCellInfoPtr &top_cell,
                                                               const std::vector<ShapeVector> &new_args_shape,
                                                               const py::object &cell, const py::args &args) {
  MS_EXCEPTION_IF_NULL(top_cell);
  // Change args shape
  for (size_t i = 0; i < args.size(); ++i) {
    top_cell->cell_self_info()->args_shape[i] = std::make_shared<abstract::Shape>(new_args_shape[i]);
    if (py::isinstance<tensor::Tensor>(args[i])) {
      auto tensor = args[i].cast<tensor::TensorPtr>();
      tensor->set_base_shape(top_cell->cell_self_info()->args_shape[i]);
    }
    const auto &arg_id = PyNativeAlgo::PyParser::GetIdByPyObj(args[i]);
    PyNativeAlgo::Common::GetPyNativeExecutor()->forward_executor()->EraseFromNodeAbsMap(arg_id);
  }
  // Set to feed dynamic map, later shapes can match it
  MS_LOG(DEBUG) << "Set dynamic input for auto dynamic shape";
  top_cell->ChangeTopCellInfo(new_args_shape.size());
  return top_cell;
}

void DynamicShape::UpdateTopCellId(const py::args &args) const {
  const auto &grad_executor = PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor();
  if (grad_executor->TopCellIsNull() || grad_executor->top_cell()->cell_self_info() == nullptr) {
    return;
  }
  const auto &top_cell = grad_executor->top_cell();
  const auto &args_id = top_cell->cell_self_info()->args_id;
  size_t arg_size = args.size();
  if (args_id.size() != arg_size) {
    return;
  }
  bool change_to_dynamic_shape = false;
  for (size_t i = 0; i < arg_size; i++) {
    const auto &arg_id = PyNativeAlgo::PyParser::GetIdByPyObj(args[i]);
    if (arg_id != args_id[i]) {
      continue;
    }
    const auto &v = PyNativeAlgo::DataConvert::PyObjToValue(args[i]);
    MS_EXCEPTION_IF_NULL(v);
    const auto &abs = v->ToAbstract()->Broaden();
    if (!abs->BuildShape()->IsDynamic()) {
      continue;
    }
    change_to_dynamic_shape = true;
    auto shape = GetShapeFromAbstract(abs)->shape();
    top_cell->cell_self_info()->args_shape[i] = std::make_shared<abstract::Shape>(shape);
  }
  if (change_to_dynamic_shape) {
    top_cell->ChangeTopCellInfo(arg_size);
  }
}

TopCellInfoPtr DynamicShape::GetTopCellWithDynamicShape(const py::object &cell, const py::args &args, bool is_auto) {
  const auto &cell_self_id = PyNativeAlgo::PyParser::GetIdByPyObj(cell);
  const auto grad_executor = PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor();
  size_t grad_order = grad_executor->grad_order();
  std::vector<TopCellInfoPtr> match_top_cell_list;
  std::copy_if(grad_executor->top_cell_list().begin(), grad_executor->top_cell_list().end(),
               std::back_inserter(match_top_cell_list), [&cell_self_id, grad_order](const TopCellInfoPtr &elem) {
                 return elem->cell_self_info() != nullptr && elem->cell_self_info()->cell_self_id == cell_self_id &&
                        grad_order == elem->grad_order() && !elem->cell_self_info()->is_unknown_rank;
               });
  for (const auto &it : match_top_cell_list) {
    std::vector<ShapeVector> new_args_shape;
    FindMatchTopCell(it, args, &new_args_shape);
    if (args.size() != new_args_shape.size()) {
      continue;
    }
    // Change top cell to be dynamic
    if (is_auto) {
      return ChangeTopCellToDynamicShapeByAuto(it, new_args_shape, cell, args);
    } else {
      return ChangeTopCellToDynamicShapeBySetInputs(it, new_args_shape, cell);
    }
  }
  // Like TrainOneStep, it is top cell, but set_inputs set for Net, so need change TrainOneStep top cell to dynamic
  // shape
  if (!is_auto) {
    UpdateTopCellId(args);
  }
  return nullptr;
}

bool DynamicShape::IsTopCellDynamic(const py::object &cell, const py::args &args) {
  const auto &cell_self_id = PyNativeAlgo::PyParser::GetIdByPyObj(cell);
  const auto grad_executor = PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor();
  size_t grad_order = grad_executor->grad_order();
  std::vector<TopCellInfoPtr> match_top_cell_list;
  std::copy_if(grad_executor->top_cell_list().begin(), grad_executor->top_cell_list().end(),
               std::back_inserter(match_top_cell_list), [&cell_self_id, grad_order](const TopCellInfoPtr &elem) {
                 return elem->cell_self_info() != nullptr && elem->cell_self_info()->cell_self_id == cell_self_id &&
                        grad_order == elem->grad_order() && !elem->cell_self_info()->is_unknown_rank;
               });
  for (const auto &it : match_top_cell_list) {
    std::vector<ShapeVector> new_args_shape;
    FindMatchTopCell(it, args, &new_args_shape);
    if (args.size() != new_args_shape.size()) {
      continue;
    }
    return true;
  }
  return false;
}

void DynamicShape::CheckPreviousTopCellCanBeDynamicShape(const py::object &cell, const py::args &args) {
  if (!PyNativeAlgo::Common::GetPyNativeExecutor()->grad_flag()) {
    return;
  }
  // In ms_function, new graph run before construct, so top cell create first; After that, set_dynamic_input call
  // in construct, here change top cell to dynamic.
  if (GetTopCellWithDynamicShape(cell, args, false) != nullptr) {
    MS_LOG(DEBUG) << "Convert cur top cell to dynamic shape.";
  }
}

void DynamicShape::FindMatchTopCell(const TopCellInfoPtr &top_cell, const py::args &args,
                                    std::vector<ShapeVector> *new_args_shape) const {
  MS_EXCEPTION_IF_NULL(top_cell);
  MS_EXCEPTION_IF_NULL(new_args_shape);
  bool change_to_unknown_rank = false;
  std::vector<TypePtr> cur_type_list;
  std::vector<ShapeVector> cur_shape_list;
  std::vector<ShapeVector> elem_shape_list;
  for (size_t i = 0; i < args.size(); ++i) {
    const auto &cur_value_abs = PyNativeAlgo::DataConvert::PyObjToValue(args[i])->ToAbstract();
    MS_EXCEPTION_IF_NULL(cur_value_abs);
    (void)cur_type_list.emplace_back(PyNativeAlgo::Common::GetTypeFromAbstract(cur_value_abs));
    (void)cur_shape_list.emplace_back(GetShapeFromAbstract(cur_value_abs)->shape());
    (void)elem_shape_list.emplace_back(top_cell->cell_self_info()->args_shape[i]->shape());
  }
  if (cur_shape_list == elem_shape_list) {
    MS_LOG(DEBUG) << "All shape is same";
    return;
  }
  for (size_t i = 0; i < args.size(); ++i) {
    const auto &elem_type = top_cell->cell_self_info()->args_type[i];
    // Type is not the same
    if (cur_type_list[i]->hash() != elem_type->hash()) {
      MS_LOG(DEBUG) << "The " << i << "th args type is not the same, cur is " << cur_type_list[i]->ToString()
                    << " and the elem is " << elem_type->ToString();
      return;
    }
    size_t cur_shape_size = cur_shape_list[i].size();
    ShapeVector new_shape;
    // Rank dynamic
    if (change_to_unknown_rank || cur_shape_size != elem_shape_list[i].size()) {
      MS_LOG(DEBUG) << "The " << i << "th args shape size is not the same, cur is " << cur_shape_size
                    << " and the elem is " << elem_shape_list[i].size() << ", change shape to dynamic rank";
      new_shape.emplace_back(abstract::Shape::kShapeRankAny);
      change_to_unknown_rank = true;
    } else {
      // Shape dynamic
      std::fill_n(std::back_inserter(new_shape), cur_shape_size, abstract::Shape::kShapeDimAny);
    }
    (void)new_args_shape->emplace_back(new_shape);
    MS_LOG(DEBUG) << "Cur shape " << cur_shape_list[i] << ", elem shape " << elem_shape_list[i] << ", new shape "
                  << new_shape;
  }
  // Change UNKNOWN_DIM to UNKNOWN_RANK if both exist
  if (change_to_unknown_rank) {
    for (auto &shape : *new_args_shape) {
      if (shape.back() == abstract::Shape::kShapeDimAny) {
        shape.clear();
        (void)shape.emplace_back(abstract::Shape::kShapeRankAny);
      }
    }
    top_cell->cell_self_info()->is_unknown_rank = true;
  }
}
}  // namespace pynative
}  // namespace mindspore
