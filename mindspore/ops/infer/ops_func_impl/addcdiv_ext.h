#ifndef MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_ADDCDIV_EXT_H_
#define MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_ADDCDIV_EXT_H_

#include <vector>
#include "ops/ops_func_impl/op_func_impl.h"

namespace mindspore{
namespace ops{
class OPS_API AddcdivExtFuncImpl : public OpFuncImpl{
    public:
        ShapeArray InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override;
        std::vector<TypeId> InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override;
        bool GeneralInferRegistered() const override { return true; };
};
}
}

#endif