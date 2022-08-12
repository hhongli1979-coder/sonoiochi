#ifndef MINDSPORE_CORE_OPS_SPARSE_TO_SPARSE_SET_OPERATION_H_
#define MINDSPORE_CORE_OPS_SPARSE_TO_SPARSE_SET_OPERATION_H_

#include <memory>
#include <vector>
#include <string>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"
#include "mindspore/core/ops/core_ops.h"

namespace mindspore {
namespace ops {
constexpr auto kNameSparseToSparseSetOperation = "SparseToSparseSetOperation";
class MIND_API SparseToSparseSetOperation : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(SparseToSparseSetOperation);
  SparseToSparseSetOperation() : BaseOperator(kNameSparseToSparseSetOperation) {
    InitIOName({"x1_indices", "x1_values", "x1_shape", "x2_indices", "x2_values", "x2_shape"}, {"y_indices", "y_values", "y_shape"});
  }
  void Init(const std::string &operation, bool validation=true) {set_attr(operation, validation);}
  void set_attr(const std::string &operation, bool validation);
  std::pair<std::string, bool> get_attr() const;

};
abstract::AbstractBasePtr SparseToSparseSetOperationInfer(const abstract::AnalysisEnginePtr &,
                                                          const PrimitivePtr &primitive,
                                                          const std::vector<abstract::AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif
