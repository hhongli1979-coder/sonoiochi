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
#include <condition_variable>
#include <mutex>
#include "include/common/utils/convert_utils_py.h"
#include "include/common/utils/stub_tensor.h"

namespace mindspore {
namespace stub {
namespace {
std::condition_variable stub_cond_var_;
std::mutex stub_mutex_;
}  // namespace

void StubNode::SetAbstract(const abstract::AbstractBasePtr &abs) {
  abstract_ = abs;
  if (wait_flag_.load()) {
    std::unique_lock<std::mutex> lock(stub_mutex_);
    stub_cond_var_.notify_all();
  }
}

void StubNode::SetValue(const ValuePtr &val) {
  value_ = val;
  if (wait_flag_.load()) {
    std::unique_lock<std::mutex> lock(stub_mutex_);
    stub_cond_var_.notify_all();
  }
}

ValuePtr StubNode::Value() {
  if (value_.get() == nullptr) {
    wait_flag_.store(true);
    std::unique_lock<std::mutex> lock(stub_mutex_);
    stub_cond_var_.wait(lock, [this] { return value_.get() == nullptr; });
    wait_flag_.store(false);
  }
  return value_;
}

py::object StubNode::GetValue() {
  auto val = Value();
  return ValueToPyData(val);
}

py::object StubNode::GetShape() {
  if (value_.get() == nullptr && abstract_.get() == nullptr) {
    wait_flag_.store(true);
    std::unique_lock<std::mutex> lock(stub_mutex_);
    stub_cond_var_.wait(lock, [this] { return value_.get() == nullptr && abstract_.get() == nullptr; });
    wait_flag_.store(false);
  }
  ShapeVector shape_vector;
  if (value_) {
    auto tensor = value_->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(tensor);
    shape_vector = tensor->shape();
  } else {
    auto base = abstract_->BuildShape();
    auto shape = base->cast<abstract::ShapePtr>();
    if (!shape) {
      MS_LOG(EXCEPTION) << "Only Tensor shape is supported by Stub now: " << base->ToString();
    }
    shape_vector = shape->shape();
  }
  auto ret = py::tuple(shape_vector.size());
  for (size_t i = 0; i < shape_vector.size(); ++i) {
    ret[i] = shape_vector[i];
  }
  return ret;
}

py::object StubNode::GetDtype() {
  if (value_.get() == nullptr && abstract_.get() == nullptr) {
    wait_flag_.store(true);
    std::unique_lock<std::mutex> lock(stub_mutex_);
    stub_cond_var_.wait(lock, [this] { return value_.get() == nullptr && abstract_.get() == nullptr; });
    wait_flag_.store(false);
  }
  TypePtr base;
  if (value_) {
    auto tensor = value_->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(tensor);
    base = tensor->Dtype();
  } else {
    base = abstract_->BuildType();
    if (base->isa<TensorType>()) {
      base = base->cast<TensorTypePtr>()->element();
    }
  }
  return py::cast(base);
}

std::pair<int, py::object> Utils::MakeMixedNodes(const abstract::AbstractBasePtr &abs,
                                                 std::vector<StubNodePtr> *stub_list) {
  if (abs->isa<abstract::AbstractTensor>()) {
    auto stub = std::make_shared<StubNode>();
    auto shape = abs->GetShapeTrack();
    if (shape && !shape->IsDynamic()) {
      stub->SetAbstract(abs);
    }
    stub_list->emplace_back(stub);
    return std::make_pair(static_cast<int>(StubNode::TENSOR), py::cast(stub));
  } else if (abs->isa<abstract::AbstractTuple>()) {
    auto seq_abs = abs->cast<abstract::AbstractTuplePtr>();
    auto elements = seq_abs->elements();
    py::tuple out(elements.size());
    for (size_t i = 0; i < elements.size(); ++i) {
      auto ret = MakeMixedNodes(elements[i], stub_list);
      out[i] = ret.second;
    }
    return std::make_pair(static_cast<int>(StubNode::TUPLE), out);
  } else if (abs->isa<abstract::AbstractList>()) {
    auto seq_abs = abs->cast<abstract::AbstractListPtr>();
    auto elements = seq_abs->elements();
    py::list out(elements.size());
    for (size_t i = 0; i < elements.size(); ++i) {
      auto ret = MakeMixedNodes(elements[i], stub_list);
      out[i] = ret.second;
    }
    return std::make_pair(static_cast<int>(StubNode::TUPLE), out);
  } else if (abs->isa<abstract::AbstractScalar>() || abs->isa<abstract::AbstractType>() ||
             abs->isa<abstract::AbstractSlice>()) {
    auto output = abs->BuildValue();
    if (output != kAnyValue) {
      // Here are some types that `output_get_by_infer_value == true`
      auto out = ValueToPyData(output);
      return std::make_pair(static_cast<int>(StubNode::SCALAR), out);
    } else {
      // In `TensorArray` case, abstract is AbstractScalar and value is Tensor.
      auto stub = std::make_shared<StubNode>();
      stub_list->emplace_back(stub);
      return std::make_pair(static_cast<int>(StubNode::TENSOR), py::cast(stub));
    }
  } else {
    MS_LOG(EXCEPTION) << "MakeStubNodesType cannot handle this type of abstract: " << abs->ToString();
  }
  return std::make_pair(0, py::object());
}

void Utils::ApplyMixedNodesValue(const ValuePtr &value, const std::vector<StubNodePtr> &stub_list) {
  int index = 0;
  ApplyMixedNodesValue(value, stub_list, &index);
  if (static_cast<size_t>(index) != stub_list.size()) {
    MS_LOG(EXCEPTION) << "Stub Tensor return value is not match";
  }
}

void Utils::ApplyMixedNodesValue(const ValuePtr &value, const std::vector<StubNodePtr> &stub_list, int *index) {
  if (value->isa<tensor::Tensor>()) {
    auto &stub = stub_list[(*index)++];
    stub->SetValue(value);
  } else if (value->isa<ValueTuple>()) {
    auto seq_value = value->cast<ValueTuplePtr>();
    auto values = seq_value->value();
    for (auto val : values) {
      ApplyMixedNodesValue(val, stub_list, index);
    }
  } else if (value->isa<ValueList>()) {
    auto seq_value = value->cast<ValueListPtr>();
    auto values = seq_value->value();
    for (auto val : values) {
      ApplyMixedNodesValue(val, stub_list, index);
    }
  }
}

void RegPyNativeAsyncStub(const py::module *m) {
  (void)py::class_<StubNode, std::shared_ptr<StubNode>>(*m, "StubNode")
    .def("get_value", &StubNode::GetValue, "get output value of async stub.")
    .def("get_shape", &StubNode::GetShape, "get output shape of async stub.")
    .def("get_dtype", &StubNode::GetDtype, "get output dtype of async stub.");
}
}  // namespace stub
}  // namespace mindspore
