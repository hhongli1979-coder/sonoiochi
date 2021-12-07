//
// Created by yangyuan on 18/12/2020.
//

#include "primitive/eltwise_obfuscator.h"

namespace mindspore {
namespace lite {
int EltwiseObfuscator::TransformFromGenOP(mindspore::schema::PrimitiveT &primitive) {
  auto genOpParam = (schema::GenOPT *)primitive.value.value;
  auto eltwiseParam = std::make_unique<schema::EltwiseT>();
  if (eltwiseParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }
  eltwiseParam->mode = genOpParam->eltwise_mode;

  primitive.value.type = schema::PrimitiveType_Eltwise;
  primitive.value.value = eltwiseParam.release();
  delete genOpParam;
  return RET_OK;
}

int EltwiseObfuscator::TransformToGenOP(std::unique_ptr<mindspore::schema::PrimitiveT> &primitive) {
  auto eltwiseParam = (schema::EltwiseT *)primitive->value.value;
  auto genOpParam = std::make_unique<schema::GenOPT>();
  if (genOpParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }
  genOpParam->eltwise_mode = eltwiseParam->mode;

  primitive->value.type = schema::PrimitiveType_GenOP;
  primitive->value.value = genOpParam.release();

  delete eltwiseParam;
  return RET_OK;
}

}  // namespace lite
}  // namespace mindspore