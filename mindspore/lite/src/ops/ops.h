#ifndef LITE_OPS_H
#define LITE_OPS_H

#include "schema/anf_ir_generated.h"

namespace mindspore::lite {
class Primitive {
 public:
  explicit Primitive(schema::Primitive type, const void *primitive) :type(type), primitive(primitive) {};
  schema::Primitive Type() const { return this->type; }
  const void *Value() const { return this->primitive; }
 protected:
  schema::Primitive type;
  const void *primitive;
};

class Conv2D : public Primitive {
 public:
  explicit Conv2D(schema::Primitive type, const schema::Conv2D *primitive) : Primitive(type, primitive) {};
  int InferShape(std::vector<tensor::Tensor *> inputs_, std::vector<tensor::Tensor *> outputs_);
};
}  // namespace mindspore::lite

#endif  // LITE_OPS_H
