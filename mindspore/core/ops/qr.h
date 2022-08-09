#ifndef MINDSPORE_CORE_OPS_QR_H_
#define MINDSPORE_CORE_OPS_QR_H_

#include <map>
#include <set>
#include <vector>
#include <string>
#include <memory>
#include <algorithm>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace ops {

constexpr auto kNameQr = "Qr";

/// \brief Qr operator prototype.
class MIND_API Qr : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(Qr);
  Qr() : BaseOperator(kNameQr) { InitIOName({"x"}, {"q", "r"}); }
  /// \brief Init.
  void Init(const bool full_matrices = false);
  /// \brief Set full_matrices.
  void set_full_matrices(const bool full_matrices);
  bool get_full_matrices() const;
};

abstract::AbstractBasePtr QrInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                  const std::vector<abstract::AbstractBasePtr> &input_args);
// using PrimQrPtr = std::shared_ptr<Qr>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_QR_H_