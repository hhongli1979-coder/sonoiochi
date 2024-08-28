//
// Created by jojo on 24-8-28.
//

#ifndef MINDSPORE_MINDSPORE_CORE_INCLUDE_IR_REFACTOR_OPERATORS_H_
#define MINDSPORE_MINDSPORE_CORE_INCLUDE_IR_REFACTOR_OPERATORS_H_

#include <functional>
#include "mindspore/core/include/mindapi/base/macros.h"

namespace mindspore {
namespace tensor {
class MsTensor;
}
}

namespace mindspore {
namespace ops {
struct MS_CORE_API add_Tensor {
  static tensor::MsTensor add(const tensor::MsTensor &self, const tensor::MsTensor &other);
};
}
}
#endif //MINDSPORE_MINDSPORE_CORE_INCLUDE_IR_REFACTOR_OPERATORS_H_
