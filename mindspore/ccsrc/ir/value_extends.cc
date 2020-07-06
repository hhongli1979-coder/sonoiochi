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

#include "ir/value.h"
#include <algorithm>
#include <memory>
#include <cmath>
#include <cfloat>

#include "pybind_api/api_register.h"
#include "pipeline/static_analysis/abstract_value.h"

namespace mindspore {
using ContextPtr = abstract::AnalysisContextPtr;

abstract::AbstractBasePtr Scalar::ToAbstract() {
  return std::make_shared<abstract::AbstractScalar>(shared_from_base<Value>());
}

abstract::AbstractBasePtr StringImm::ToAbstract() {
  return std::make_shared<abstract::AbstractScalar>(shared_from_base<Value>(), std::make_shared<String>());
}

abstract::AbstractBasePtr RefKey::ToAbstract() {
  auto refkey = std::make_shared<abstract::AbstractRefKey>();
  refkey->set_value(shared_from_base<Value>());
  return refkey;
}

abstract::AbstractBasePtr Ref::ToAbstract() {
  auto refkey = std::make_shared<abstract::AbstractRefKey>();
  refkey->set_value(std::make_shared<RefKey>(tag_));
  abstract::AbstractBasePtr refed = nullptr;
  if (type_->isa<TensorType>()) {
    refed = std::make_shared<abstract::AbstractTensor>(type_->cast<TensorTypePtr>()->element(), shape_);
  } else {
    refed = std::make_shared<abstract::AbstractNone>();
  }
  auto ref = std::make_shared<abstract::AbstractRef>(refkey, refed);
  ref->set_value(shared_from_base<Value>());
  return ref;
}

abstract::AbstractBasePtr AnyValue::ToAbstract() { return std::make_shared<abstract::AbstractScalar>(); }

abstract::AbstractBasePtr ValueTuple::ToAbstract() {
  abstract::AbstractBasePtrList a_list;
  (void)std::transform(elements_.begin(), elements_.end(), std::back_inserter(a_list), [](const ValuePtr &ele) {
    MS_EXCEPTION_IF_NULL(ele);
    return ele->ToAbstract();
  });
  return std::make_shared<abstract::AbstractTuple>(a_list);
}

abstract::AbstractBasePtr ValueList::ToAbstract() {
  abstract::AbstractBasePtrList a_list;
  (void)std::transform(elements_.begin(), elements_.end(), std::back_inserter(a_list), [](const ValuePtr &ele) {
    MS_EXCEPTION_IF_NULL(ele);
    return ele->ToAbstract();
  });
  return std::make_shared<abstract::AbstractList>(a_list);
}

abstract::AbstractBasePtr ValueSlice::ToAbstract() {
  MS_EXCEPTION_IF_NULL(start_);
  MS_EXCEPTION_IF_NULL(stop_);
  MS_EXCEPTION_IF_NULL(step_);
  abstract::AbstractBasePtr start = start_->ToAbstract();
  abstract::AbstractBasePtr end = stop_->ToAbstract();
  abstract::AbstractBasePtr step = step_->ToAbstract();
  return std::make_shared<abstract::AbstractSlice>(start, end, step);
}

abstract::AbstractBasePtr KeywordArg::ToAbstract() {
  MS_EXCEPTION_IF_NULL(value_);
  abstract::AbstractBasePtr argument = value_->ToAbstract();
  return std::make_shared<abstract::AbstractKeywordArg>(key_, argument);
}

abstract::AbstractBasePtr ValueDictionary::ToAbstract() {
  std::vector<std::pair<std::string, abstract::AbstractBasePtr>> kv;
  (void)std::transform(
    key_values_.begin(), key_values_.end(), std::back_inserter(kv),
    [](const std::pair<std::string, ValuePtr> &item) { return std::make_pair(item.first, item.second->ToAbstract()); });
  return std::make_shared<abstract::AbstractDictionary>(kv);
}

REGISTER_PYBIND_DEFINE(
  RefKey, ([](const py::module *m) {
    (void)py::class_<RefKey, std::shared_ptr<RefKey>>(*m, "RefKey").def(py::init<std::string>(), py::arg("tag"));
    (void)py::class_<Ref, std::shared_ptr<Ref>>(*m, "Ref")
      .def(py::init<std::string, TypePtr, std::vector<int>>(), py::arg("tag"), py::arg("type"), py::arg("shape"))
      .def("set_tag", &Ref::set_tag, "set tag")
      .def(py::pickle(
        [](const Ref &r) {  // __getstate__
          /* Return a tuple that fully encodes the state of the object */
          return py::make_tuple(r.tag(), r.type(), r.shape());
        },
        [](const py::tuple &t) {  // __setstate__
          if (t.size() != 3) {
            throw std::runtime_error("Invalid state!");
          }
          /* Create a new C++ instance */
          Ref data(t[0].cast<std::string>(), t[1].cast<TypePtr>(), t[2].cast<std::vector<int>>());
          return data;
        }));
  }));
}  // namespace mindspore
