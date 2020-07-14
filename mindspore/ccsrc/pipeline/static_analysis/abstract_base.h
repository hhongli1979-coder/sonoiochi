/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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

#ifndef PIPELINE_STATIC_ANALYSIS_ABSTRACT_BASE_H_
#define PIPELINE_STATIC_ANALYSIS_ABSTRACT_BASE_H_

#include <utility>
#include <vector>
#include <string>
#include <unordered_map>
#include <memory>

#include "utils/log_adapter.h"
#include "utils/hashing.h"
#include "ir/base.h"
#include "ir/dtype.h"
#include "ir/value.h"
#include "pipeline/static_analysis/dshape.h"

namespace mindspore {
namespace abstract {
class AbstractBase;
using AbstractBasePtrList = std::vector<AbstractBasePtr>;

// The base class for abstract value. The abstract value is used in evaluating
// to express the type, shape, and value of the real value.
class AbstractBase : public Base {
 public:
  explicit AbstractBase(const ValuePtr &value = nullptr, const TypePtr &type = kAnyType,
                        const BaseShapePtr &shape = kNoShape)
      : value_(value), type_(type), shape_(shape), sparse_grad_("") {}
  ~AbstractBase() override = default;
  MS_DECLARE_PARENT(AbstractBase, Base)

  std::size_t hash() const override { return tid(); }
  std::string ToString() const override;

  virtual bool operator==(const AbstractBase &other) const;
  void set_value(const ValuePtr &value) { value_ = value; }
  void set_sparse_grad(const std::string &sparse_grad) { sparse_grad_ = sparse_grad; }
  void set_type(const TypePtr &type) { type_ = type; }
  void set_shape(const BaseShapePtr &shape) { shape_ = shape; }
  void set_value_desc(const std::string &desc) { value_desc_ = desc; }
  const std::string &value_desc() const { return value_desc_; }
  ValuePtr GetValueTrack() const { return value_; }
  const std::string &sparse_grad() const { return sparse_grad_; }
  TypePtr GetTypeTrack() const { return type_; }
  BaseShapePtr GetShapeTrack() const { return shape_; }

  // Try build a real value from an abstract value. If the value cannot be built,
  // a default value (AnyValue) is returned.
  ValuePtr BuildValue() const;

  virtual TypePtr BuildType() const { return kTypeNone; };
  virtual BaseShapePtr BuildShape() const { return kNoShape; }
  virtual AbstractBasePtr Clone() const { return nullptr; };
  virtual AbstractBasePtr Broaden() const;
  virtual AbstractBasePtr Join(const AbstractBasePtr &) { return shared_from_base<AbstractBase>(); }

  friend std::ostream &operator<<(std::ostream &os, const std::shared_ptr<AbstractBase> &a) {
    os << a->ToString();
    return os;
  }

 protected:
  // default implementation, it can be overwritten by subclass;
  virtual ValuePtr RealBuildValue() const { return kAnyValue; }

 private:
  ValuePtr value_;
  TypePtr type_;
  BaseShapePtr shape_;
  std::string value_desc_;  // store initial value description for error report
  std::string sparse_grad_;
};

struct AbstractBasePtrListHasher {
  std::size_t operator()(const AbstractBasePtrList &args_spec_list) const;
};

struct AbstractBasePtrListEqual {
  bool operator()(const AbstractBasePtrList &lhs, const AbstractBasePtrList &rhs) const;
};

std::size_t AbstractBasePtrListHash(const AbstractBasePtrList &args_spec_list);
bool AbstractBasePtrListDeepEqual(const AbstractBasePtrList &lhs, const AbstractBasePtrList &rhs);


class AbstractType : public AbstractBase {
public:
    explicit AbstractType(const TypePtr &type) : AbstractBase(type, kTypeType) {
      if (type == nullptr) {
        MS_LOG(EXCEPTION) << "type is nullptr";
      }
    }
    ~AbstractType() override = default;
    MS_DECLARE_PARENT(AbstractType, AbstractBase)

    std::string ToString() const override;
    bool operator==(const AbstractBase &other) const override;

    TypePtr BuildType() const override { return std::make_shared<TypeType>(); }
    AbstractBasePtr Clone() const override;
    AbstractBasePtr Broaden() const override { return Clone(); }
};
using AbstractTypePtr = std::shared_ptr<AbstractType>;

class AbstractSequeue : public AbstractBase {
public:
    explicit AbstractSequeue(const AbstractBasePtrList &elements) : elements_(elements) {}
    ~AbstractSequeue() override = default;
    MS_DECLARE_PARENT(AbstractSequeue, AbstractBase)

    TypePtrList ElementsType() const;
    BaseShapePtrList ElementsShape() const;
    AbstractBasePtrList ElementsClone() const;
    AbstractBasePtrList ElementsBroaden() const;

    template <typename T>
    ValuePtr ElementsBuildValue() const;

    template <typename T>
    AbstractBasePtr ElementsJoin(const AbstractBasePtr &other);

    std::size_t size() const { return elements_.size(); }
    const AbstractBasePtrList &elements() const { return elements_; }

    std::size_t hash() const override;
    std::string ToString() const override;
    const AbstractBasePtr operator[](const std::size_t &dim) const;

protected:
    AbstractBasePtrList elements_;
};
using AbstractSequeuePtr = std::shared_ptr<AbstractSequeue>;

class AbstractTuple : public AbstractSequeue {
public:
    explicit AbstractTuple(const AbstractBasePtrList &elements) : AbstractSequeue(elements) {}

    ~AbstractTuple() override = default;
    MS_DECLARE_PARENT(AbstractTuple, AbstractSequeue)

    TypePtr BuildType() const override { return std::make_shared<Tuple>(ElementsType()); }

    BaseShapePtr BuildShape() const override { return std::make_shared<TupleShape>(ElementsShape()); }

    AbstractBasePtr Clone() const override { return std::make_shared<AbstractTuple>(ElementsClone()); }

    AbstractBasePtr Broaden() const override { return std::make_shared<AbstractTuple>(ElementsBroaden()); }

    std::string ToString() const override { return type_name() + "(" + AbstractSequeue::ToString() + ")"; }

    bool operator==(const AbstractTuple &other) const;
    bool operator==(const AbstractBase &other) const override;

    AbstractBasePtr Join(const AbstractBasePtr &other) override;
protected:
    ValuePtr RealBuildValue() const override { return ElementsBuildValue<ValueTuple>(); }
};
using AbstractTuplePtr = std::shared_ptr<AbstractTuple>;

}  // namespace abstract
}  // namespace mindspore
#endif  // PIPELINE_STATIC_ANALYSIS_ABSTRACT_VALUE_H_
