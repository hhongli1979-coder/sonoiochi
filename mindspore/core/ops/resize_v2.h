#ifndef MINDSPORE_CORE_OPS_RESIZE_V2_H_
#define MINDSPORE_CORE_OPS_RESIZE_V2_H_

#include <map>
#include <vector>
#include <string>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace ops {
constexpr auto kNameResizeV2 = "ResizeV2";
class MIND_API ResizeV2 : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(ResizeV2);
  /// \brief Constructor.
  ResizeV2() : BaseOperator(kNameResizeV2) { InitIOName({"x", "roi", "scales", "sizes"}, {"y"}); }

  void Init(const std::string coordinate_transformation_mode = "pytorch_half_pixel",
            const std::string mode = "nearest");

  void set_coordinate_transformation_mode(const std::string coordinate_transformation_mode);
  std::string get_coordinate_transformation_mode() const;

  void set_mode(const std::string mode);
  std::string get_mode() const;

};

abstract::AbstractBasePtr ResizeV2Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                        const std::vector<abstract::AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_RESIZE_V2_H_
