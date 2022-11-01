#ifndef MINDSPORE_CORE_OPS_SPARSE_TO_SPARSE_SET_OPERATION_H_
#define MINDSPORE_CORE_OPS_SPARSE_TO_SPARSE_SET_OPERATION_H_

#include <memory>
#include <vector>
#include "mindapi/base/types.h"
#include "ops/base_operator.h"
#include <string>

namespace mindspore {
namespace ops {
constexpr auto kNameSparseToSparseSetOperation = "SparseToSparseSetOperation";
/// \brief Applies set operation along last dimension of 2 `Tensor` inputs.
/// Refer to Python API @ref mindspore.ops.SparseToSparseSetOperation for more details.
class MIND_API SparseToSparseSetOperation : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(SparseToSparseSetOperation);
  /// \brief Constructor.
  SparseToSparseSetOperation() : BaseOperator(kNameSparseToSparseSetOperation) {
    InitIOName({"x1_indices", "x1_values", "x1_shape", "x2_indices", "x2_values", "x2_shape"},
               {"y_indices", "y_values", "y_shape"});

  }
  /// \brief Init. Refer to the parameters of Python API @ref mindspore.ops.SparseToSparseSetOperation for more details.
  void Init() {}
  std::string get_operation() const;
};
abstract::AbstractBasePtr SparseToSparseSetOperationInfer(const abstract::AnalysisEnginePtr &,
                                                          const PrimitivePtr &primitive,
                                                          const std::vector<abstract::AbstractBasePtr> &input_args);
using kSparseToSparseSetOperationPtr = std::shared_ptr<SparseToSparseSetOperation>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_SPARSE_TO_SPARSE_SET_OPERATION_H_
