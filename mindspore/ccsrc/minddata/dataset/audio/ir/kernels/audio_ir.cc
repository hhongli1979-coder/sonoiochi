/**
 * Copyright 2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "minddata/dataset/audio/ir/kernels/audio_ir.h"
#include "minddata/dataset/audio/kernels/magphase_op.h"

namespace mindspore {
namespace dataset {

namespace audio {

<<<<<<< HEAD

MagphaseOperation::MagphaseOperation(float power)
    : power_(power) {}

Status MagphaseOperation::ValidateParams() {
    return Status::OK();
}


std::shared_ptr<TensorOp> MagphaseOperation::Build(){
=======
// MagphaseOperation 类的构造函数
//MagphaseOperation::MagphaseOperation(std::vector<float> power)
//    : power_(power) {}
MagphaseOperation::MagphaseOperation(float power)
    : power_(power) {}

// MagphaseOperation 的入参校验，注意对算子运算造成异常的参数进行校验
Status MagphaseOperation::ValidateParams() {
// 对 Magphase 算子的入参做一些校验
//    RETURN_IF_NOT_OK(ValidateVectorSize("Resize", size_));
// 返回一个正常的状态码
    return Status::OK();
}

// 在此处构建一个 MagphaseOp 并返回即可
std::shared_ptr<TensorOp> MagphaseOperation::Build(){
//    std::shared_ptr<MagphaseOp> tensor_op = std::make_shared<MagphaseOp>(Arg1_,Arg2_,Arg3_);
//    float power = 1.0;
//    std::shared_ptr<MagphaseOp> tensor_op = std::make_shared<MagphaseOp>(power);
//    return tensor_op;
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
    return std::make_shared<MagphaseOp>(power_);
}

}  // namespace audio
}  // namespace dataset
}  // namespace mindspore
