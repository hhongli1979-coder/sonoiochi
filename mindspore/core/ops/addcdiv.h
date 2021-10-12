#ifndef MINDSPORE_CORE_OPS_ABS_H_
#define MINDSPORE_CORE_OPS_ABS_H_
#include <vector>
#include <memory>

#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
	namespace ops {

		constexpr auto kNameAddcdiv = "Addcdiv";

		class MS_CORE_API Addcdiv: public PrimitiveC {
			public:

			  Addcdiv() : PrimitiveC(kNameAddcdiv) { InitIOName({"input_data","input_x","input_y","value"}, {"output"}); }
			  explicit Addcdiv(const std::string k_name) : PrimitiveC(k_name) { InitIOName({"input_data","input_x","input_y","value"}, {"output"});
			  ~Addcdiv() = default;
			  MS_DECLARE_PARENT(Addcdiv, PrimitiveC);
		};

		AbstractBasePtr AddcdivInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args);

		using PrimAddcdivPtr = std::shared_ptr<Addcdiv>;

	}  // namespace ops
}  // namespace mindspore