#include <vector>
#include <memory>
#include <bitset>
#include "ops/view/squeeze_strides_calc.h"

constexpr size_t dim_bitset_size = 64;

namespace mindspore::ops{
    TensorStorageInfoPtrList SqueezeCalc(const PrimitivePtr &prim, const std::vector<ValuePtr> &inputs){
    if (inputs.size() != 2) {
        return {};
    }

    for (auto it : inputs) {
        if (it == nullptr) {
            return {};
        }
    }

    if (!inputs[0]->isa<tensor::Tensor>()||!inputs[1]->isa<ValueSequence>()) {
        return {};
    }


    auto tensor = inputs[0]->cast<tensor::TensorPtr>();
    auto axis = GetValue<std::vector<int64_t>>(inputs[1]);
    MS_EXCEPTION_IF_NULL(tensor);

    auto old_tensor_info = GetOldTensorInfo(tensor);

    auto oldShape = old_tensor_info->old_shape;
    auto oldStrides = old_tensor_info->old_strides;
    auto oldStorageOffset = old_tensor_info->old_offset;
    const size_t ndims = oldShape.size();

    if(ndims == 0){
        //无需变换，直接return
        bool is_contiguous = IsContiguous(oldShape, oldStrides);
        auto newStorageInfo = std::make_shared<TensorStorageInfo>(oldShape, oldStrides,oldStorageOffset, 
        old_tensor_info->ori_shape, old_tensor_info->ori_strides, is_contiguous);
        return {newStorageInfo};
    }else{
        std::bitset<dim_bitset_size> seen;
        if(ndims > dim_bitset_size){
            MS_LOG(EXCEPTION) << "only tensors up to " << dim_bitset_size << "dims are supported";
        }

        if(axis.empty()){
            //全部维度为1都可见
            for(size_t d = 0; d < ndims; d++){
                seen[d] = true;
            }
        }else{
            for(auto dim: axis){
                size_t wrap_dim = (size_t)DynamicDimWrap(dim, (int64_t)ndims);
                if(seen[wrap_dim]){
                    MS_LOG(EXCEPTION) << "dim " << dim << " appears multiple times in the list of dims";
                }
                seen[wrap_dim] = true;
            }
        }

        // 开始删除可见维度中维度为1的shape
        ShapeVector newShape;
        StridesVecotr newStrides;
        for(size_t d = 0; d < ndims; d++){
            if(!seen[d]||oldShape[d] != 1){
                newShape.push_back(oldShape[d]);
                newStrides.push_back(oldStrides[d]);
            }
        }

        bool is_contiguous = IsContiguous(newShape, newStrides);
        auto newStorageInfo = std::make_shared<TensorStorageInfo>(newShape, newStrides,oldStorageOffset,
        old_tensor_info->ori_shape, old_tensor_info->ori_strides,is_contiguous);
        return {newStorageInfo};
    }

    } 
REG_VIEW_STRIDES_CALC_FUN(Squeeze, SqueezeCalc);

}// namespace mindspore::ops