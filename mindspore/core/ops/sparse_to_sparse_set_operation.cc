#include "ops/sparse_to_sparse_set_operation.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore
{
    namespace ops
    {
        using mindspore::abstract::AbstractTensor;
        using mindspore::abstract::AbstractTuple;

        void SparseToSparseSetOperation::set_attr(const std::string &operation, bool validation){
            AddAttr("set_operation", api::MakeValue(operation));
            AddAttr("validation", api::MakeValue(validation));
        }
        std::pair<std::string, bool> SparseToSparseSetOperation::get_attr() const{
            auto operation = GetValue<std::string>(GetAttr("set_operation"));
            auto validation = GetValue<bool>(GetAttr("validation"));
            return std::pair<std::string, bool>(operation, validation);
        }
        // .cc
        AbstractBasePtr SparseToSparseSetOperationInfer(const abstract::AnalysisEnginePtr &,
                                                        const PrimitivePtr &primitive,
                                                        const std::vector<abstract::AbstractBasePtr> &input_args)
        {
            MS_EXCEPTION_IF_NULL(primitive);
            const std::string op_name = primitive->name();
            const int kNumOfInputs = 6;
            mindspore::abstract::CheckArgsSize(op_name, input_args, kNumOfInputs);
            auto a_indices = mindspore::abstract::CheckArg<AbstractTensor>(op_name, input_args, 0);
            auto a_values = mindspore::abstract::CheckArg<AbstractTensor>(op_name, input_args, 1);
            auto a_shape = mindspore::abstract::CheckArg<AbstractTensor>(op_name, input_args, 2);
            auto b_indices = mindspore::abstract::CheckArg<AbstractTensor>(op_name, input_args, 3);
            auto b_values = mindspore::abstract::CheckArg<AbstractTensor>(op_name, input_args, 4);
            auto b_shape = mindspore::abstract::CheckArg<AbstractTensor>(op_name, input_args, 5);

            MS_EXCEPTION_IF_NULL(a_indices);
            MS_EXCEPTION_IF_NULL(a_values);
            MS_EXCEPTION_IF_NULL(a_shape);
            MS_EXCEPTION_IF_NULL(b_indices);
            MS_EXCEPTION_IF_NULL(b_values);
            MS_EXCEPTION_IF_NULL(b_shape);

            const std::set<TypePtr> index_valid_types = {kInt64};
            const std::set<TypePtr> value_valid_types = {kInt8, kInt16, kUInt8, kUInt16, kInt32, kInt64, kString};
            CheckAndConvertUtils::CheckTensorTypeValid("x1_indices", a_indices->BuildType(), index_valid_types, op_name);
            CheckAndConvertUtils::CheckTensorTypeValid("x2_indices", b_indices->BuildType(), index_valid_types, op_name);
            CheckAndConvertUtils::CheckTensorTypeValid("x1_shape", a_shape->BuildType(), index_valid_types, op_name);
            CheckAndConvertUtils::CheckTensorTypeValid("x2_shape", b_shape->BuildType(), index_valid_types, op_name);
            CheckAndConvertUtils::CheckTensorTypeValid("x1_values", a_values->BuildType(), value_valid_types, op_name);
            CheckAndConvertUtils::CheckTensorTypeValid("x2_values", b_values->BuildType(), value_valid_types, op_name);

            auto a_indices_type = a_indices->element()->BuildType();
            auto b_indices_type = b_indices->element()->BuildType();
            auto a_shape_type = a_shape->element()->BuildType();
            auto b_shape_type = b_shape->element()->BuildType();
            auto a_value_type = a_values->element()->BuildType();
            auto b_value_type = b_values->element()->BuildType();

            auto CheckSameType = [&](const mindspore::TypePtr a_dtype, const mindspore::TypePtr b_dtype,
                                     const std::string &a_arg_name, const std::string &b_arg_name,
                                     const std::string &op_name)
            {
                if (a_dtype->type_id() != b_dtype->type_id())
                {
                    MS_EXCEPTION(mindspore::TypeError) << "For " << op_name << ", the type of " << a_arg_name << ", and " << b_arg_name
                                                       << " should be the same data type, but got type of x1_value is "
                                                       << a_dtype->ToString() << ", and type of x2_value is " << b_dtype->ToString();
                }
            };

            CheckSameType(a_value_type, b_value_type, "x1_values", "x2_values", op_name);
            CheckSameType(a_indices_type, b_indices_type, "x1_indices", "x2_indices", op_name);
            CheckSameType(a_shape_type, b_shape_type, "x1_shape", "x2_shape", op_name);

            // check dimensions
            // 2-D indices
            auto a_indices_shape = a_indices->shape()->shape();
            auto b_indices_shape = b_indices->shape()->shape();
            // 1-D values
            auto a_values_shape = a_values->shape()->shape();
            auto b_values_shape = b_values->shape()->shape();
            // 1-D shape
            auto a_shape_shape = a_shape->shape()->shape();
            auto b_shape_shape = b_shape->shape()->shape();

            auto CheckShapeDim = [&](const size_t sparse_shape_size, const size_t expected_dim, const std::string &arg_name,
                                     const std::string &op_name)
            {
                if (sparse_shape_size != expected_dim)
                {
                    MS_EXCEPTION(mindspore::ValueError) << "For " << op_name << ", " << arg_name << " must be a " << expected_dim
                                                        << "-dimensional tensor, but got a " << sparse_shape_size
                                                        << "-dimensional tensor.";
                }
            };

            CheckShapeDim(a_indices_shape.size(), 2, "x1_indices", op_name);
            CheckShapeDim(b_indices_shape.size(), 2, "x2_indices", op_name);
            CheckShapeDim(a_values_shape.size(), 1, "x1_values", op_name);
            CheckShapeDim(b_values_shape.size(), 1, "x2_values", op_name);
            CheckShapeDim(a_shape_shape.size(), 1, "x1_shape", op_name);
            CheckShapeDim(b_shape_shape.size(), 1, "x2_shape", op_name);

            if (a_indices_shape[1] != b_indices_shape[1])
            {
                MS_EXCEPTION(mindspore::ValueError) << "For " << op_name << ", x1 and x2 should have same dimensions.";
            }

            std::vector<int64_t> y_indices_shape{a_indices_shape[0] + b_indices_shape[0], a_indices_shape[1]};
            std::vector<int64_t> y_values_shape{a_values_shape[0] + b_values_shape[0]};
            std::vector<int64_t> y_shape_shape = a_shape_shape;

            y_indices_shape = std::vector<int64_t>{-1, -1};
            y_values_shape = std::vector<int64_t>{-1};

            auto y_shape = std::make_shared<abstract::AbstractTensor>(kInt64, y_shape_shape);
            auto y_indices = std::make_shared<abstract::AbstractTensor>(kInt64, y_indices_shape);
            auto y_values = std::make_shared<abstract::AbstractTensor>(a_value_type, y_values_shape);
            AbstractBasePtrList ret = {y_indices, y_values, y_shape};
            return std::make_shared<AbstractTuple>(ret);
        }
        MIND_API_OPERATOR_IMPL(SparseToSparseSetOperation, BaseOperator);
        REGISTER_PRIMITIVE_EVAL_IMPL(SparseToSparseSetOperation, prim::kPrimSparseToSparseSetOperation, SparseToSparseSetOperationInfer, nullptr, true);
    }
}
