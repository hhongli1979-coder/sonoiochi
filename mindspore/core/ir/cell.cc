/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "ir/cell.h"

#include <utility>
#include <map>
#include <algorithm>

#include "pipeline/jit/parse/python_adapter.h"
#include "pipeline/jit/parse/data_converter.h"
#include "pipeline/jit/parse/method_map.h"
#include "pybind11/pytypes.h"
#include "utils/convert_utils.h"

#include "pybind_api/api_register.h"
#include "pybind_api/export_flags.h"

namespace mindspore {
using mindspore::abstract::AbstractFunction;

abstract::AbstractBasePtr Cell::ToAbstract() {
  std::vector<abstract::AbstractAttribute> abs_attrs;
  std::transform(attrs_.begin(), attrs_.end(), std::back_inserter(abs_attrs),
                 [](std::pair<std::string, ValuePtr> attr) -> abstract::AbstractAttribute {
                   return std::make_pair(attr.first, attr.second->ToAbstract());
                 });
  auto abs = std::make_shared<abstract::AbstractCell>(shared_from_base<Named>(), abs_attrs);
  abs->set_value(shared_from_base<Value>());
  return abs;
}

bool Cell::operator==(const Value &other) const {
  if (other.isa<Cell>()) {
    auto other_prim = static_cast<const Cell &>(other);
    return *this == other_prim;
  } else {
    return false;
  }
}

bool Cell::operator==(const Cell &other) const {
  if (name() != other.name()) {
    return false;
  }
  if (attrs_.size() != other.attrs_.size()) {
    return false;
  }
  auto all = std::all_of(attrs_.begin(), attrs_.end(), [&other](const std::pair<std::string, ValuePtr> &item) -> bool {
    if (item.second == nullptr) {
      return false;
    }
    auto iter = other.attrs_.find(item.first);
    if (iter == other.attrs_.end()) {
      return false;
    }
    return *item.second == *iter->second;
  });
  return all;
}

std::string Cell::GetAttrString() const {
  std::ostringstream buffer;
  bool begin = true;
  buffer << "{" << std::endl;
  for (auto &attr : attrs_) {
    if (!begin) {
      buffer << ", " << std::endl;
    } else {
      begin = false;
    }
    buffer << attr.first << ":" << attr.second->ToString();
  }
  buffer << "}";
  return buffer.str();
}

FuncGraphPtr Cell::GetMethod(const std::string &attr_name) {
  auto attr = GetAttr(attr_name);
  FuncGraphPtr func = nullptr;
  if (attr && attr->isa<FuncGraph>()) {
    func = attr->cast<FuncGraphPtr>();
    parse::InsertCellInputsMixedPrecisionCast(func);
    return func;
  }
  return parse::GetCellMethod(shared_from_base<Cell>(), attr_name);
}

std::string Cell::ToString() const {
  std::ostringstream buffer;
  buffer << "Cell " << name();
  return buffer.str();
}

ValuePtr ParameterToRefKey(const py::object &obj) {
  // get the parameter name from parameter object
  auto name_attr = parse::python_adapter::GetPyObjAttr(obj, "name");
  if (py::isinstance<py::none>(name_attr)) {
    MS_LOG(EXCEPTION) << "Parameter object should have name attribute";
  }

  std::string param_name = py::cast<std::string>(name_attr);
  return std::make_shared<RefKey>(param_name);
}

void Cell::AddPyAttr(const std::string &name, const py::object &obj) {
  std::string attr_name = name;
  ValuePtr converted_ret = nullptr;
  if (py::isinstance<py::module>(obj)) {
    MS_LOG(EXCEPTION) << "Cell set_attr failed, attr should not be py::module";
  }
  bool converted = parse::ConvertData(obj, &converted_ret, true);
  if (!converted) {
    MS_LOG(ERROR) << "Attribute convert error with type: " << std::string(py::str(obj));
  } else {
    AddAttr(attr_name, converted_ret);
  }
}

void Cell::DelPyAttr(const std::string &name) { attrs_.erase(name); }

REGISTER_PYBIND_DEFINE(Cell, ([](const py::module *m) {
                         (void)py::class_<Cell, std::shared_ptr<Cell>>(*m, "Cell_")
                           .def_readonly(PYTHON_CELL_FLAG, &Cell::parse_info_)
                           .def(py::init<std::string &>())
                           .def("__str__", &Cell::ToString)
                           .def("_add_attr", &Cell::AddPyAttr, "Add Cell attr.")
                           .def("_del_attr", &Cell::DelPyAttr, "Delete Cell attr.")
                           .def(
                             "construct", []() { MS_LOG(EXCEPTION) << "we should define `construct` for all `cell`."; },
                             "construct");
                       }));
}  // namespace mindspore
