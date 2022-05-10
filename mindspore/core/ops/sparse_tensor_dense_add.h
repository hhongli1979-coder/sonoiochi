#ifndef MINDSPORE_CORE_OPS_SPARSE_TO_DENSE_H_
#define MINDSPORE_CORE_OPS_SPARSE_TO_DENSE_H_
#include <vector>
#include <memory>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameSparseTensorDenseAdd = "SparseTensorDenseAdd";
/// \brief Converts a sparse representation into a dense tensor.
/// Refer to Python API @ref mindspore.ops.SparseToDense for more details.
class MS_CORE_API SparseTensorDenseAdd : public PrimitiveC {
 public:
  /// \brief Constructor.
  SparseTensorDenseAdd() : PrimitiveC(kNameSparseTensorDenseAdd) { InitIOName({"x1_indices", "x1_values", "x1_shape", "x2"}, {"output"}); }
  /// \brief Destructor.
  ~SparseTensorDenseAdd() = default;
  MS_DECLARE_PARENT(SparseTensorDenseAdd, PrimitiveC);
  /// \brief Init.
  void Init() {}
};
AbstractBasePtr SparseTensorDenseAddInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_SPARSE_TO_DENSE_H_