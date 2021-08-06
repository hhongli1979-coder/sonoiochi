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
#include "common/data_transpose_utils.h"
#include <memory>
#include <unordered_map>
#include <vector>

namespace nnie {
namespace {
enum kTransFilterType {
  kKCHW2HWCK,  // 0
  kKCHW2KHWC,
  kCKHW2KHWC,
  kCKHW2HWCK,
  kKCHW2HWKC,
  kCKHW2HWKC,
  kHWCK2KCHW,
  kHWCK2CKHW,
  kHWKC2KCHW,
  kHWKC2CKHW,
  kNHWC2KCHW,  // 10
  kNHWC2CKHW,
  kNHWC2HWCK,
  kKHWC2HWCK,
  kCHWK2HWCK,
  kKHWC2CHWK,
  kCHWK2KHWC,
  kKHWC2KCHW,
  kCKHW2KCHW,
  kCHWK2KCHW,
  kKCHW2CKHW,  // 20
  kHWCK2KHWC,
  kHWKC2KHWC
};
enum NHWC_SHAPE { NHWC_N = 0, NHWC_H = 1, NHWC_W = 2, NHWC_C = 3 };
enum HWCK_SHAPE { HWCK_H = 0, HWCK_W = 1, HWCK_C = 2, HWCK_K = 3 };
enum HWKC_SHAPE { HWKC_H = 0, HWKC_W = 1, HWKC_K = 2, HWKC_C = 3 };
enum KCHW_SHAPE { KCHW_K = 0, KCHW_C = 1, KCHW_H = 2, KCHW_W = 3 };
enum CKHW_SHAPE { CKHW_C = 0, CKHW_K = 1, CKHW_H = 2, CKHW_W = 3 };
enum CHWK_SHAPE { CHWK_C = 0, CHWK_H = 1, CHWK_W = 2, CHWK_K = 3 };
enum KHWC_SHAPE { KHWC_K = 0, KHWC_H = 1, KHWC_W = 2, KHWC_C = 3 };
}  // namespace

STATUS GetFilterDim(const std::vector<int64_t> &oriDims, kTransFilterType type, int64_t *filterK, int64_t *filterC,
                    int64_t *filterH, int64_t *filterW) {
  MS_ASSERT(oriDims.size() == 4);
  std::unordered_map<kTransFilterType, int> maps = {
    {kKCHW2HWCK, 1}, {kKCHW2HWKC, 1}, {kKCHW2KHWC, 1}, {kKCHW2CKHW, 1}, {kCKHW2HWCK, 2}, {kCKHW2HWKC, 2},
    {kCKHW2KHWC, 2}, {kHWCK2KCHW, 3}, {kHWCK2CKHW, 3}, {kHWCK2KHWC, 3}, {kHWKC2KCHW, 4}, {kHWKC2CKHW, 4},
    {kHWKC2KHWC, 4}, {kNHWC2KCHW, 5}, {kNHWC2HWCK, 5}, {kNHWC2CKHW, 5}, {kKHWC2KCHW, 5}, {kCHWK2HWCK, 6},
    {kCHWK2KHWC, 6}, {kCHWK2KCHW, 6}, {kKHWC2HWCK, 7}, {kKHWC2CHWK, 7},
  };
  if (maps.find(type) == maps.end()) {
    MS_LOG(ERROR) << "Unsupported transFilterType: " << type;
    return RET_ERROR;
  }
  switch (maps.find(type)->second) {
    case 1:
      *filterK = oriDims.at(KCHW_K);
      *filterC = oriDims.at(KCHW_C);
      *filterH = oriDims.at(KCHW_H);
      *filterW = oriDims.at(KCHW_W);
      break;
    case 2:
      *filterC = oriDims.at(CKHW_C);
      *filterK = oriDims.at(CKHW_K);
      *filterH = oriDims.at(CKHW_H);
      *filterW = oriDims.at(CKHW_W);
      break;
    case 3:
      *filterH = oriDims.at(HWCK_H);
      *filterW = oriDims.at(HWCK_W);
      *filterC = oriDims.at(HWCK_C);
      *filterK = oriDims.at(HWCK_K);
      break;
    case 4:
      *filterH = oriDims.at(HWKC_H);
      *filterW = oriDims.at(HWKC_W);
      *filterK = oriDims.at(HWKC_K);
      *filterC = oriDims.at(HWKC_C);
      break;
    case 5:
      *filterK = oriDims.at(NHWC_N);
      *filterH = oriDims.at(NHWC_H);
      *filterW = oriDims.at(NHWC_W);
      *filterC = oriDims.at(NHWC_C);
      break;
    case 6:
      *filterC = oriDims.at(CHWK_C);
      *filterH = oriDims.at(CHWK_H);
      *filterW = oriDims.at(CHWK_W);
      *filterK = oriDims.at(CHWK_K);
      break;
    case 7:
      *filterK = oriDims.at(KHWC_K);
      *filterH = oriDims.at(KHWC_H);
      *filterW = oriDims.at(KHWC_W);
      *filterC = oriDims.at(KHWC_C);
      break;
    default:
      MS_LOG(ERROR) << "Unsupported transFilterType: " << type;
      return RET_ERROR;
  }
  return RET_OK;
}

STATUS SetFilterDim(const mindspore::tensor::TensorPtr &tensor, kTransFilterType type, int32_t filterK, int32_t filterC,
                    int32_t filterH, int32_t filterW) {
  MS_ASSERT(tensor != nullptr);
  std::unordered_map<kTransFilterType, int> maps = {
    {kKCHW2HWCK, 1}, {kCKHW2HWCK, 1}, {kNHWC2HWCK, 1}, {kKHWC2HWCK, 1}, {kCHWK2HWCK, 1}, {kKCHW2HWKC, 2},
    {kCKHW2HWKC, 2}, {kHWCK2KCHW, 3}, {kHWKC2KCHW, 3}, {kNHWC2KCHW, 3}, {kKHWC2KCHW, 3}, {kCHWK2KCHW, 3},
    {kHWCK2CKHW, 4}, {kHWKC2CKHW, 4}, {kNHWC2CKHW, 4}, {kKCHW2CKHW, 4}, {kKHWC2CHWK, 5}, {kKCHW2KHWC, 6},
    {kCKHW2KHWC, 6}, {kCHWK2KHWC, 6}, {kHWCK2KHWC, 6}, {kHWKC2KHWC, 6},
  };
  if (maps.find(type) == maps.end()) {
    MS_LOG(ERROR) << "Unsupported transFilterType: " << type;
    return RET_ERROR;
  }

  switch (maps.find(type)->second) {
    case 1:
      tensor->set_shape({filterH, filterW, filterC, filterK});
      break;
    case 2:
      tensor->set_shape({filterH, filterW, filterK, filterC});
      break;
    case 3:
      tensor->set_shape({filterK, filterC, filterH, filterW});
      break;
    case 4:
      tensor->set_shape({filterC, filterK, filterH, filterW});
      break;
    case 5:
      tensor->set_shape({filterC, filterH, filterW, filterK});
      break;
    case 6:
      tensor->set_shape({filterK, filterH, filterW, filterC});
      break;
    default:
      MS_LOG(ERROR) << "Unsupported transFilterType: " << type;
      return RET_ERROR;
  }
  return RET_OK;
}

template <typename T>
void TransFilterDataCHWK(kTransFilterType type, int32_t filterK, int32_t filterC, int32_t filterH, int32_t filterW,
                         T *p1Buff, T *p2Buff, T *weightData, const std::unique_ptr<T[]> &buf) {
  for (int c = 0; c < filterC; ++c) {
    for (int h = 0; h < filterH; ++h) {
      for (int w = 0; w < filterW; ++w) {
        for (int k = 0; k < filterK; ++k) {
          p1Buff = weightData + ((c * filterH * filterW * filterK) + (h * filterW * filterK) + (w * filterK) + (k));
          if (type == kCHWK2HWCK) {
            p2Buff = buf.get() + ((h * filterW * filterC * filterK) + (w * filterC * filterK) + (c * filterK) + (k));
          } else if (type == kCHWK2KHWC) {
            p2Buff = buf.get() + ((k * filterH * filterW * filterC) + (h * filterW * filterC) + (w * filterC) + (c));
          }
          *p2Buff = *p1Buff;
        }
      }
    }
  }
}
template <typename T>
void TransFilterDataKHWC(kTransFilterType type, int32_t filterK, int32_t filterC, int32_t filterH, int32_t filterW,
                         T *p1Buff, T *p2Buff, T *weightData, const std::unique_ptr<T[]> &buf) {
  for (int k = 0; k < filterK; ++k) {
    for (int h = 0; h < filterH; ++h) {
      for (int w = 0; w < filterW; ++w) {
        for (int c = 0; c < filterC; ++c) {
          p1Buff = weightData + ((k * filterH * filterW * filterC) + (h * filterW * filterC) + (w * filterC) + (c));
          p2Buff = buf.get() + ((h * filterW * filterC * filterK) + (w * filterC * filterK) + (c * filterK) + (k));
          *p2Buff = *p1Buff;
        }
      }
    }
  }
}

template <typename T>
void TransFilterDataKCHW(kTransFilterType type, int32_t filterK, int32_t filterC, int32_t filterH, int32_t filterW,
                         T *p1Buff, T *p2Buff, T *weightData, const std::unique_ptr<T[]> &buf) {
  for (int k = 0; k < filterK; ++k) {
    for (int c = 0; c < filterC; ++c) {
      for (int h = 0; h < filterH; ++h) {
        for (int w = 0; w < filterW; ++w) {
          p1Buff = weightData + ((k * filterC * filterH * filterW) + (c * filterH * filterW) + (h * filterW) + (w));
          if (type == kKCHW2HWCK) {
            p2Buff = buf.get() + ((h * filterW * filterC * filterK) + (w * filterC * filterK) + (c * filterK) + (k));
          } else if (type == kKCHW2KHWC) {
            p2Buff = buf.get() + ((k * filterH * filterW * filterC) + (h * filterW * filterC) + (w * filterC) + (c));
          } else if (type == kKCHW2CKHW) {
            p2Buff = buf.get() + ((c * filterK * filterH * filterW) + (k * filterH * filterW) + (h * filterW) + (w));
          } else {
            p2Buff = buf.get() + ((h * filterW * filterK * filterC) + (w * filterK * filterC) + (k * filterC) + (c));
          }
          *p2Buff = *p1Buff;
        }
      }
    }
  }
}

template <typename T>
void TransFilterDataCKHW(kTransFilterType type, int32_t filterK, int32_t filterC, int32_t filterH, int32_t filterW,
                         T *p1Buff, T *p2Buff, T *weightData, const std::unique_ptr<T[]> &buf) {
  for (int c = 0; c < filterC; ++c) {
    for (int k = 0; k < filterK; ++k) {
      for (int h = 0; h < filterH; ++h) {
        for (int w = 0; w < filterW; ++w) {
          p1Buff = weightData + ((c * filterK * filterH * filterW) + (k * filterH * filterW) + (h * filterW) + (w));
          if (type == kCKHW2HWCK) {
            p2Buff = buf.get() + ((h * filterW * filterC * filterK) + (w * filterC * filterK) + (c * filterK) + (k));
          } else if (type == kCKHW2KHWC) {
            p2Buff = buf.get() + ((k * filterH * filterW * filterC) + (h * filterW * filterC) + (w * filterC) + (c));
          } else {
            p2Buff = buf.get() + ((h * filterW * filterK * filterC) + (w * filterK * filterC) + (k * filterC) + (c));
          }
          *p2Buff = *p1Buff;
        }
      }
    }
  }
}
template <typename T>
void TransFilterDataHWCK(kTransFilterType type, int32_t filterK, int32_t filterC, int32_t filterH, int32_t filterW,
                         T *p1Buff, T *p2Buff, T *weightData, const std::unique_ptr<T[]> &buf) {
  for (int h = 0; h < filterH; ++h) {
    for (int w = 0; w < filterW; ++w) {
      for (int c = 0; c < filterC; ++c) {
        for (int k = 0; k < filterK; ++k) {
          p1Buff = weightData + ((h * filterW * filterC * filterK) + (w * filterC * filterK) + (c * filterK) + (k));
          if (type == kHWCK2KCHW) {
            p2Buff = buf.get() + ((k * filterC * filterH * filterW) + (c * filterH * filterW) + (h * filterW) + (w));
          } else if (type == kHWCK2CKHW) {
            p2Buff = buf.get() + ((c * filterK * filterH * filterW) + (k * filterH * filterW) + (h * filterW) + (w));
          } else {
            p2Buff = buf.get() + ((k * filterH * filterW * filterC) + (h * filterW * filterC) + (w * filterC) + (c));
          }
          *p2Buff = *p1Buff;
        }
      }
    }
  }
}

template <typename T>
void TransFilterDataHWKC(kTransFilterType type, int32_t filterK, int32_t filterC, int32_t filterH, int32_t filterW,
                         T *p1Buff, T *p2Buff, T *weightData, const std::unique_ptr<T[]> &buf) {
  for (int h = 0; h < filterH; ++h) {
    for (int w = 0; w < filterW; ++w) {
      for (int c = 0; c < filterC; ++c) {
        for (int k = 0; k < filterK; ++k) {
          p1Buff = weightData + ((h * filterW * filterC * filterK) + (w * filterC * filterK) + (k * filterC) + (c));
          if (type == kHWKC2KCHW) {
            p2Buff = buf.get() + ((k * filterC * filterH * filterW) + (c * filterH * filterW) + (h * filterW) + (w));
          } else {
            p2Buff = buf.get() + ((c * filterK * filterH * filterW) + (k * filterH * filterW) + (h * filterW) + (w));
          }
          *p2Buff = *p1Buff;
        }
      }
    }
  }
}

template <typename T>
void TransFilterDataNHWC(kTransFilterType type, int32_t filterK, int32_t filterC, int32_t filterH, int32_t filterW,
                         T *p1Buff, T *p2Buff, T *weightData, const std::unique_ptr<T[]> &buf) {
  for (int k = 0; k < filterK; ++k) {
    for (int h = 0; h < filterH; ++h) {
      for (int w = 0; w < filterW; ++w) {
        for (int c = 0; c < filterC; ++c) {
          p1Buff = weightData + ((k * filterH * filterW * filterC) + (h * filterW * filterC) + (w * filterC) + (c));
          if (type == kNHWC2HWCK) {
            p2Buff = buf.get() + ((h * filterW * filterC * filterK) + (w * filterC * filterK) + (c * filterK) + (k));
          } else if (type == kNHWC2CKHW) {
            p2Buff = buf.get() + ((c * filterK * filterH * filterW) + (k * filterH * filterW) + (h * filterW) + (w));
          } else {
            p2Buff = buf.get() + ((k * filterC * filterH * filterW) + (c * filterH * filterW) + (h * filterW) + (w));
          }
          *p2Buff = *p1Buff;
        }
      }
    }
  }
}

template <typename T>
void TransFilterDataKHWC2CHWK(kTransFilterType type, int32_t filterK, int32_t filterC, int32_t filterH, int32_t filterW,
                              T *p1Buff, T *p2Buff, T *weightData, const std::unique_ptr<T[]> &buf) {
  for (int k = 0; k < filterK; ++k) {
    for (int h = 0; h < filterH; ++h) {
      for (int w = 0; w < filterW; ++w) {
        for (int c = 0; c < filterC; ++c) {
          p1Buff = weightData + ((k * filterH * filterW * filterC) + (h * filterW * filterC) + (w * filterC) + (c));
          p2Buff = buf.get() + ((c * filterK * filterH * filterW) + (h * filterK * filterW) + (w * filterK) + (k));
          *p2Buff = *p1Buff;
        }
      }
    }
  }
}

template <typename T>
static STATUS TransFilterData(const mindspore::tensor::TensorPtr &tensor, kTransFilterType type, int32_t filterK,
                              int32_t filterC, int32_t filterH, int32_t filterW) {
  MS_ASSERT(tensor != nullptr);
  int count = filterH * filterW * filterC * filterK;
  if (count <= 0) {
    MS_LOG(ERROR) << "Dim size invalid";
    return RET_ERROR;
  }
  std::unique_ptr<T[]> buf(new (std::nothrow) T[count]);
  if (buf == nullptr) {
    MS_LOG(ERROR) << "new buf failed";
    return RET_ERROR;
  }

  void *originWeightData = tensor->data_c();
  T *weightData = static_cast<T *>(originWeightData);

  if (weightData == nullptr) {
    MS_LOG(ERROR) << "weightData is nullptr";
    return RET_ERROR;
  }
  T *p1Buff = nullptr;
  T *p2Buff = nullptr;

  std::unordered_map<kTransFilterType, int> maps = {
    {kCHWK2HWCK, 1}, {kCHWK2KHWC, 1}, {kKHWC2HWCK, 2}, {kKCHW2HWCK, 3}, {kKCHW2CKHW, 3}, {kKCHW2KHWC, 3},
    {kKCHW2HWKC, 3}, {kCKHW2HWCK, 4}, {kCKHW2KHWC, 4}, {kCKHW2HWKC, 4}, {kHWCK2KCHW, 5}, {kHWCK2CKHW, 5},
    {kHWCK2KHWC, 5}, {kCHWK2KCHW, 5}, {kHWKC2KCHW, 6}, {kHWKC2KHWC, 6}, {kHWKC2CKHW, 6}, {kNHWC2HWCK, 7},
    {kNHWC2KCHW, 7}, {kKHWC2KCHW, 7}, {kNHWC2CKHW, 7}, {kKHWC2CHWK, 8},
  };
  if (maps.find(type) == maps.end()) {
    MS_LOG(ERROR) << "Unsupported transFilterType: " << type;
    return RET_ERROR;
  }
  switch (maps.find(type)->second) {
    case 1: {
      TransFilterDataCHWK(type, filterK, filterC, filterH, filterW, p1Buff, p2Buff, weightData, buf);
    } break;
    case 2: {
      TransFilterDataKHWC(type, filterK, filterC, filterH, filterW, p1Buff, p2Buff, weightData, buf);
    } break;
    case 3: {
      TransFilterDataKCHW(type, filterK, filterC, filterH, filterW, p1Buff, p2Buff, weightData, buf);
    } break;
    case 4: {
      TransFilterDataCKHW(type, filterK, filterC, filterH, filterW, p1Buff, p2Buff, weightData, buf);
    } break;
    case 5: {
      TransFilterDataHWCK(type, filterK, filterC, filterH, filterW, p1Buff, p2Buff, weightData, buf);
    } break;
    case 6: {
      TransFilterDataHWKC(type, filterK, filterC, filterH, filterW, p1Buff, p2Buff, weightData, buf);
    } break;
    case 7: {
      TransFilterDataNHWC(type, filterK, filterC, filterH, filterW, p1Buff, p2Buff, weightData, buf);
    } break;
    case 8: {
      TransFilterDataKHWC2CHWK(type, filterK, filterC, filterH, filterW, p1Buff, p2Buff, weightData, buf);
    } break;
    default: {
      MS_LOG(ERROR) << "Unsupported transFilterType: " << type;
      return RET_ERROR;
    }
  }

  auto ret = ::memcpy_s(tensor->data_c(), count * sizeof(T), buf.get(), count * sizeof(T));
  if (ret != EOK) {
    MS_LOG(ERROR) << "memcpy_s failed: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

template <typename T>
static STATUS TransFilterFormat(const mindspore::tensor::TensorPtr &tensor, kTransFilterType type) {
  MS_ASSERT(tensor != nullptr);
  auto oriDims = tensor->shape_c();
  if (oriDims.size() != kInputSizeFour) {
    MS_LOG(ERROR) << "Filter dim-num is not supported, dim-num: " << oriDims.size();
    return RET_ERROR;
  }

  int64_t filterH;
  int64_t filterW;
  int64_t filterC;
  int64_t filterK;
  auto status = GetFilterDim(oriDims, type, &filterK, &filterC, &filterH, &filterW);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "GetFilterDim failed: " << status;
    return status;
  }
  status = SetFilterDim(tensor, type, filterK, filterC, filterH, filterW);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "SetFilterDim failed: " << status;
    return status;
  }
  status = TransFilterData<T>(tensor, type, filterK, filterC, filterH, filterW);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "TransFilterData failed: " << status;
    return status;
  }

  return RET_OK;
}

STATUS TransFilterFormatWithType(const mindspore::tensor::TensorPtr &tensor, mindspore::TypeId data_type,
                                 kTransFilterType trans_filter_type) {
  if (data_type == mindspore::kNumberTypeFloat32) {
    return TransFilterFormat<float>(tensor, trans_filter_type);
  } else if (data_type == mindspore::kNumberTypeUInt8) {
    return TransFilterFormat<uint8_t>(tensor, trans_filter_type);
  } else if (data_type == mindspore::kNumberTypeInt8) {
    return TransFilterFormat<int8_t>(tensor, trans_filter_type);
  } else if (data_type == mindspore::kNumberTypeFloat16) {
    return TransFilterFormat<float16>(tensor, trans_filter_type);
  } else {
    MS_LOG(ERROR) << "Unsupported data_type: " << data_type;
    return RET_ERROR;
  }
}

STATUS TransFilterFormat(const mindspore::tensor::TensorPtr &tensor, mindspore::Format src_format,
                         mindspore::Format dst_format) {
  if (tensor == nullptr) {
    return RET_ERROR;
  }
  auto ori_dims = tensor->shape_c();
  if (ori_dims.size() != kInputSizeFour) {
    MS_LOG(ERROR) << "Filter dim-num is not supported, dim-num: " << ori_dims.size();
    return RET_ERROR;
  }
  auto data_type = tensor->data_type();
  STATUS status;
  std::unordered_map<mindspore::Format, kTransFilterType> khwc_trans_maps = {
    {mindspore::KCHW, kKCHW2KHWC}, {mindspore::CKHW, kCKHW2KHWC}, {mindspore::CHWK, kCHWK2KHWC},
    {mindspore::HWCK, kHWCK2KHWC}, {mindspore::HWKC, kHWKC2KHWC},
  };
  std::unordered_map<mindspore::Format, kTransFilterType> hwck_trans_maps = {
    {mindspore::KCHW, kKCHW2HWCK},
    {mindspore::KHWC, kKHWC2HWCK},
    {mindspore::CKHW, kCKHW2HWCK},
    {mindspore::CHWK, kCHWK2HWCK},
  };
  std::unordered_map<mindspore::Format, kTransFilterType> kchw_trans_maps = {
    {mindspore::HWCK, kHWCK2KCHW}, {mindspore::HWKC, kHWKC2KCHW}, {mindspore::KHWC, kKHWC2KCHW},
    {mindspore::CKHW, kCKHW2KCHW}, {mindspore::CHWK, kCHWK2KCHW},
  };
  std::unordered_map<mindspore::Format, kTransFilterType> ckhw_trans_maps = {
    {mindspore::HWCK, kHWCK2CKHW}, {mindspore::HWKC, kHWKC2CKHW}, {mindspore::KCHW, kKCHW2CKHW}};
  std::unordered_map<mindspore::Format, kTransFilterType> chwk_trans_maps = {{mindspore::KHWC, kKHWC2CHWK}};
  if (src_format == dst_format) {
    return RET_OK;
  }
  switch (dst_format) {
    case mindspore::KHWC: {
      if (khwc_trans_maps.find(src_format) == khwc_trans_maps.end()) {
        MS_LOG(ERROR) << "the format to another format don't support";
        return RET_ERROR;
      }
      status = TransFilterFormatWithType(tensor, data_type, khwc_trans_maps.find(src_format)->second);
    } break;
    case mindspore::HWCK: {
      if (hwck_trans_maps.find(src_format) == hwck_trans_maps.end()) {
        MS_LOG(ERROR) << "the format to another format don't support";
        return RET_ERROR;
      }
      status = TransFilterFormatWithType(tensor, data_type, hwck_trans_maps.find(src_format)->second);
    } break;
    case mindspore::KCHW: {
      if (kchw_trans_maps.find(src_format) == kchw_trans_maps.end()) {
        MS_LOG(ERROR) << "the format to another format don't support";
        return RET_ERROR;
      }
      status = TransFilterFormatWithType(tensor, data_type, kchw_trans_maps.find(src_format)->second);
    } break;
    case mindspore::CKHW: {
      if (ckhw_trans_maps.find(src_format) == ckhw_trans_maps.end()) {
        MS_LOG(ERROR) << "the format to another format don't support";
        return RET_ERROR;
      }
      status = TransFilterFormatWithType(tensor, data_type, ckhw_trans_maps.find(src_format)->second);
    } break;
    case mindspore::CHWK: {
      if (chwk_trans_maps.find(src_format) == chwk_trans_maps.end()) {
        MS_LOG(ERROR) << "the format to another format don't support";
        return RET_ERROR;
      }
      status = TransFilterFormatWithType(tensor, data_type, chwk_trans_maps.find(src_format)->second);
    } break;
    default:
      MS_LOG(ERROR) << "src format to dst format don't support";
      return RET_ERROR;
  }
  if (status != RET_OK) {
    MS_LOG(ERROR) << "TransFilterData failed: " << status;
    return status;
  }
  return RET_OK;
}
}  // namespace nnie
