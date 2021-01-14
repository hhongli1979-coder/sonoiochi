/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "src/ops/primitive_c.h"
#ifdef PRIMITIVE_WRITEABLE
#include <memory>
#include <map>

#include "tools/converter/quantizer/quantize_util.h"

#endif
namespace mindspore {
namespace lite {
#ifdef PRIMITIVE_WRITEABLE
std::vector<int> CastToInt(const ValuePtr &value) {
  if (value == nullptr) {
    MS_LOG(WARNING) << "valueptr is nullptr.";
    return {};
  }
  std::vector<int> cur_value;
  if (utils::isa<ValueSequeuePtr>(value)) {
    if (value->cast<ValueSequeuePtr>()->value().front()->type()->number_type() == kNumberTypeInt64) {
      auto origin_value = GetValue<std::vector<int64_t>>(value);
      for (size_t index = 0; index < origin_value.size(); ++index) {
        cur_value.push_back(static_cast<int>(origin_value[index]));
      }
    } else {
      cur_value = GetValue<std::vector<int>>(value);
    }
  } else {
    if (value->type()->number_type() == kNumberTypeInt64) {
      cur_value.push_back(static_cast<int>(GetValue<int64_t>(value)));
    } else {
      cur_value.push_back(GetValue<int>(value));
    }
  }
  return cur_value;
}

schema::PrimitiveT *PrimitiveC::primitiveT() const { return this->primitive_; }

void PrimitiveC::ClearPrimitiveT() { this->primitive_ = nullptr; }

std::shared_ptr<PrimitiveC> GetReturnPrim() {
  auto return_primitiveT = new (std::nothrow) schema::PrimitiveT;
  // if (return_primitiveT == nullptr) {
  //   MS_LOG(ERROR) << "new PrimitiveT failed";
  //   return nullptr;
  // }
  // return_primitiveT->value.type = schema::PrimitiveType_Return;
  // return_primitiveT->value.value = new (std::nothrow) schema::ReturnT;
  // if (return_primitiveT->value.value == nullptr) {
  //   MS_LOG(ERROR) << "new ReturnT failed";
  //   delete (return_primitiveT);
  //   return nullptr;
  // }
  // return std::make_shared<Return>(return_primitiveT);

  return std::make_shared<PrimitiveC>(return_primitiveT);
}

std::shared_ptr<PrimitiveC> GetMakeTuplePrim() {
  auto make_tuple_primitiveT = new (std::nothrow) schema::PrimitiveT;
  // if (make_tuple_primitiveT == nullptr) {
  //   MS_LOG(ERROR) << "new PrimitiveT failed";
  //   return nullptr;
  // }
  // make_tuple_primitiveT->value.type = schema::PrimitiveType_MakeTuple;
  // make_tuple_primitiveT->value.value = new (std::nothrow) schema::MakeTupleT;
  // if (make_tuple_primitiveT->value.value == nullptr) {
  //   MS_LOG(ERROR) << "new MakeTupleT failed";
  //   delete (make_tuple_primitiveT);
  //   return nullptr;
  // }
  // return std::make_shared<MakeTuple>(make_tuple_primitiveT);

  return std::make_shared<PrimitiveC>(make_tuple_primitiveT);
}

std::shared_ptr<PrimitiveC> GetTupleGetItemPrim() {
  auto tuple_get_item_primitiveT = new (std::nothrow) schema::PrimitiveT();
  // if (tuple_get_item_primitiveT == nullptr) {
  //   MS_LOG(ERROR) << "new PrimitiveT failed";
  //   return nullptr;
  // }
  // tuple_get_item_primitiveT->value.type = schema::PrimitiveType_TupleGetItem;
  // tuple_get_item_primitiveT->value.value = new (std::nothrow) schema::TupleGetItemT;
  // if (tuple_get_item_primitiveT->value.value == nullptr) {
  //   MS_LOG(ERROR) << "new TupleGetItemT failed";
  //   delete (tuple_get_item_primitiveT);
  //   return nullptr;
  // }
  // return std::make_shared<TupleGetItem>(tuple_get_item_primitiveT);

  return std::make_shared<PrimitiveC>(tuple_get_item_primitiveT);
}

template <typename T, typename = std::enable_if<std::is_base_of<PrimitiveC, T>::value>>
std::shared_ptr<PrimitiveC> NewPrimitiveC(const Primitive &prim, const std::vector<AnfNodePtr> &inputs,
                                          const schema::QuantType &quantType) {
  auto primc = std::make_shared<T>();
  if (primc == nullptr) {
    MS_LOG(ERROR) << "make_shared PrimitiveC failed";
    return nullptr;
  }
  //  primc->set_quant_type(quantType);  // NOTE:shield
  auto ret = primc->UnPackAttr(prim, inputs);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "UnPackAttr failed";
    return nullptr;
  }
  return primc;
}

std::shared_ptr<PrimitiveC> PrimitiveC::Create(const Primitive &prim, const std::vector<AnfNodePtr> &inputs,
                                               const schema::QuantType &quantType) {
  return nullptr;
}

PrimitiveC *PrimitiveC::Create(mindspore::schema::PrimitiveT *primitive) { return nullptr; }

#else
void PrimitiveC::set_quant_type(schema::QuantType quant_type) { this->quant_type_ = quant_type; }
schema::QuantType PrimitiveC::quant_type() const { return quant_type_; }
#endif

int PrimitiveC::Type() const {
  if (this->primitive_ == nullptr) {
    return schema::PrimitiveType_NONE;
  }
#ifdef PRIMITIVE_WRITEABLE
  return this->primitive_->value.type;
#else
  return this->primitive_->value_type();
#endif
}
// bool PrimitiveC::infer_flag() const { return this->infer_flag_; }

// void PrimitiveC::set_infer_flag(bool flag) { this->infer_flag_ = flag; }

// int PrimitiveC::InferShape(std::vector<lite::Tensor *> inputs, std::vector<lite::Tensor *> outputs) {
//   auto input = inputs.front();
//   MS_ASSERT(input != nullptr);
//   auto output = outputs.front();
//   MS_ASSERT(output != nullptr);
//   output->set_shape(input->shape());
//   output->set_data_type(input->data_type());
//   output->set_format(input->format());
//   return 0;
// }

}  // namespace lite
}  // namespace mindspore
