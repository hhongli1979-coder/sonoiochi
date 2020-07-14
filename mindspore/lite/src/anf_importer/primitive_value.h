//
// Created by hgq on 2020/7/8.
//

#ifndef LITE_LITE_PRIMITIVE_H
#define LITE_LITE_PRIMITIVE_H

#include "ir/value.h"
#include "src/ops/ops.h"

namespace mindspore::lite {
class PrimitiveValue : public Value {
 public:
  explicit PrimitiveValue(const lite::Primitive *prim) : primitive(prim) {};

  const lite::Primitive *GetPrimitive() const {
    return this->primitive;
  }
  MS_DECLARE_PARENT(PrimitiveValue, Value)
  bool operator==(const Value &rhs) const override {
    if (rhs.isa<PrimitiveValue>()) {
      auto other_prim = static_cast<const PrimitiveValue &>(rhs);
      return *this == other_prim;
    } else {
      return false;
    }
  }

 protected:
  const lite::Primitive *primitive = nullptr;
};
}

#endif  // LITE_LITE_PRIMITIVE_H
