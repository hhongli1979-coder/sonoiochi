#ifndef MINDSPORE_CORE_OPS_NEXTAFTER_H_
#define MINDSPORE_CORE_OPS_NEXTAFTER_H_
#include <vector>
#include <memory>

#include "ops/base_operator.h"
#include "ops/op_utils.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace ops {
constexpr auto kNameNextAfter = "NextAfter";
/// \brief Computes the boolean value of \f$x<y\f$ element-wise.
/// Refer to Python API @ref mindspore.ops.Less for more details.
class MS_CORE_API NextAfter : public BaseOperator {
 public:
  /// \brief Constructor.
  NextAfter() : BaseOperator(kNameNextAfter) { InitIOName({"x1", "x2"}, {"output"}); }
  /// \brief Destructor.
  void Init() const {}
  MIND_API_BASE_MEMBER(NextAfter);

};
AbstractBasePtr NextAfterInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                               const std::vector<AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_NEXTAFTER_H_
