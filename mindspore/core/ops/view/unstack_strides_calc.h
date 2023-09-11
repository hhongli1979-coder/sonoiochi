#ifndef MINDSPORE_CORE_OPS_VIEW_UNSTACK_STRIDES_CALC_H
#define MINDSPORE_CORE_OPS_VIEW_UNSTACK_STRIDES_CALC_H

#include <vector>
#include "ops/view/view_strides_calculator.h"

namespace mindspore {
namespace ops {
TensorStorageInfoPtrList UnstackCalc(const PrimitivePtr &prim, const std::vector<ValuePtr> &inputs);

}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_VIEW_UNSTACK_STRIDES_CALC_H
