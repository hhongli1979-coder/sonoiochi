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

#include "parser/caffe_upsample_parser.h"
#include <memory>
#include <unordered_map>
#include <map>
#include <string>
#include "ops/custom.h"

namespace mindspore {
namespace lite {
namespace {
bool CheckInputParam(const caffe::UpsampleParameter &upsample_param) {
  if ((upsample_param.has_upsample_h() && upsample_param.has_upsample_w()) ||
      (!upsample_param.has_scale() && upsample_param.has_scale_h() && upsample_param.has_scale_w()) ||
      (!upsample_param.has_scale_h() && !upsample_param.has_scale_w())) {
    return true;
  }
  return false;
}
int GenCustomAttrs(std::map<std::string, std::vector<uint8_t>> *custom_attrs, int upsample_h, int upsample_w,
                   int scale_h, int scale_w, bool pad_out_h, bool pad_out_w) {
  std::vector<uint8_t> upsample_h_attr(sizeof(int32_t));
  if (memcpy_s(upsample_h_attr.data(), upsample_h_attr.size() * sizeof(uint8_t), &upsample_h, sizeof(int32_t)) != EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return RET_ERROR;
  }
  (*custom_attrs)["upsample_h"] = upsample_h_attr;

  std::vector<uint8_t> upsample_w_attr(sizeof(int32_t));
  if (memcpy_s(upsample_w_attr.data(), upsample_w_attr.size() * sizeof(uint8_t), &upsample_w, sizeof(int32_t)) != EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return RET_ERROR;
  }
  (*custom_attrs)["upsample_w"] = upsample_w_attr;

  std::vector<uint8_t> scale_h_attr(sizeof(int32_t));
  if (memcpy_s(scale_h_attr.data(), scale_h_attr.size() * sizeof(uint8_t), &scale_h, sizeof(int32_t)) != EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return RET_ERROR;
  }
  (*custom_attrs)["scale_h"] = scale_h_attr;

  std::vector<uint8_t> scale_w_attr(sizeof(int32_t));
  if (memcpy_s(scale_w_attr.data(), scale_w_attr.size() * sizeof(uint8_t), &scale_w, sizeof(int32_t)) != EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return RET_ERROR;
  }
  (*custom_attrs)["scale_w"] = scale_w_attr;

  std::vector<uint8_t> pad_out_h_attr(sizeof(bool));
  if (memcpy_s(pad_out_h_attr.data(), pad_out_h_attr.size() * sizeof(uint8_t), &pad_out_h, sizeof(bool)) != EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return RET_ERROR;
  }
  (*custom_attrs)["pad_out_h"] = pad_out_h_attr;

  std::vector<uint8_t> pad_out_w_attr(sizeof(bool));
  if (memcpy_s(pad_out_w_attr.data(), pad_out_w_attr.size() * sizeof(uint8_t), &pad_out_w, sizeof(bool)) != EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return RET_ERROR;
  }
  (*custom_attrs)["pad_out_w"] = pad_out_w_attr;
  return RET_OK;
}
}  // namespace
ops::PrimitiveC *CaffeUpsampleParser::Parse(const caffe::LayerParameter &proto, const caffe::LayerParameter &weight) {
  auto prim = std::make_unique<ops::Custom>();
  prim->set_type("Upsample");

  std::map<std::string, std::vector<uint8_t>> custom_attrs;
  if (proto.has_upsample_param()) {
    const auto &upsample_param = proto.upsample_param();
    if (CheckInputParam(upsample_param)) {
      // get upsample scale
      int upsample_scale = upsample_param.scale();
      std::vector<uint8_t> upsample_scale_attr(sizeof(int32_t));
      if (memcpy_s(upsample_scale_attr.data(), upsample_scale_attr.size() * sizeof(uint8_t), &upsample_scale,
                   sizeof(int32_t)) != EOK) {
        MS_LOG(ERROR) << "memcpy_s failed.";
        return nullptr;
      }
      custom_attrs["upsample_scale"] = upsample_scale_attr;
      if (proto.bottom_size() == 2) {
        int32_t upsample_h, upsample_w, scale_h, scale_w;
        bool pad_out_h, pad_out_w;
        if (upsample_param.has_upsample_h() && upsample_param.has_upsample_w()) {
          upsample_h = upsample_param.upsample_h();
          upsample_w = upsample_param.upsample_w();
          if (upsample_h <= 1 || upsample_w <= 1) {
            MS_LOG(ERROR) << "upsample_w && upsample_w must greater than 1.";
            return nullptr;
          }
        } else {
          upsample_h = -1;  // flag to calculate in infershape
          upsample_w = -1;
        }
        if (!upsample_param.has_scale_h()) {
          scale_h = upsample_scale;
          scale_w = upsample_scale;
        } else {
          scale_h = upsample_param.scale_h();
          scale_w = upsample_param.scale_w();
        }
        if (scale_h <= 1 || scale_w <= 1) {
          MS_LOG(ERROR) << "scale_h && scale_w must greater than 1.";
          return nullptr;
        }
        pad_out_h = upsample_param.pad_out_h();
        pad_out_w = upsample_param.pad_out_w();
        if ((pad_out_h && scale_h != 2) || (pad_out_w && scale_w != 2)) {
          MS_LOG(ERROR) << "output height/weight padding requires scale_h/scale_w == 2.";
          return nullptr;
        }
        if (GenCustomAttrs(&custom_attrs, upsample_h, upsample_w, scale_h, scale_w, pad_out_h, pad_out_w) != RET_OK) {
          MS_LOG(ERROR) << "gen custom attrs failed";
          return nullptr;
        }
      }
      prim->set_attr(custom_attrs);
    } else {
      MS_LOG(ERROR)
        << "upsample_h & upsample_w are required, else (DEPRECATED) scale OR scale_h & scale_w are required.";
      return nullptr;
    }
  }
  return prim.release();
}

CaffeNodeRegistrar g_caffeUpsampleParser("Upsample", new CaffeUpsampleParser());
}  // namespace lite
}  // namespace mindspore
