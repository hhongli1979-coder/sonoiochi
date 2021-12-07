//
// Created by yangyuan on 15/12/2020.
//

#ifndef OBFUSCATOR_SOFTMAX_OBFUSCATOR_H
#define OBFUSCATOR_SOFTMAX_OBFUSCATOR_H

#include "src/common/file_utils.h"
#include "tools/obfuscator/primitive/primitive_obfuscator.h"

namespace mindspore {
namespace lite {
class SoftMaxObfuscator : public PrimitiveObfuscator {
 public:
  SoftMaxObfuscator() = default;
  ~SoftMaxObfuscator() = default;
  int TransformFromGenOP(mindspore::schema::PrimitiveT &primitive) override;
  int TransformToGenOP(std::unique_ptr<mindspore::schema::PrimitiveT> &primitive) override;
};

}  // namespace lite
}  // namespace mindspore
#endif  // OBFUSCATOR_SOFTMAX_OBFUSCATOR_H
