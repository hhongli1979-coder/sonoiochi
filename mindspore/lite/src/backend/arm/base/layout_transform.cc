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

#include "src/backend/arm/base/layout_transform.h"

namespace mindspore::kernel {
#ifdef ENABLE_FP16
LayoutConvertor LayoutTransformFp16(FormatConvertOption option, const void *src, void *dst, int batch, int plane,
                                    int channel) {
  // todo
  switch (option) {
    case NHWCToNCHW:
      break;
    case NHWCToNC4HW4:
      break;
    case NHWCToNC8HW8:
      break;
    case NHWCToNC16HW16:
      break;
    case NC4HW4ToNHWC:
      break;
    case NC8HW8ToNHWC:
      break;
    case NC16HW16ToNHWC:
      break;
    case NCHWToNHWC:
      break;
    case NCHWToNC4HW4:
      break;
    case NCHWToNC8HW8:
      break;
    case NCHWToNC16HW16:
      break;
    case NC4HW4ToNCHW:
      break;
    case NC8HW8ToNCHW:
      break;
    case NC16HW16ToNCHW:
      break;
    case NC4HW4ToNC8HW8:
      break;
    case NC4HW4ToNC16HW16:
      break;
    case NC8HW8ToNC4HW4:
      break;
    case NC16HW16ToNC4HW4:
      break;
    case NC8HW8ToNC16HW16:
      break;
    case NC16HW16ToNC8HW8:
      break;
    case OPTION_UNKNOWN:
      break;
    default:
      break;
  }
  return nullptr;
}
#endif
LayoutConvertor LayoutTransformFp32(FormatConvertOption option, const void *src, void *dst, int batch, int plane,
                                    int channel) {
  // todo
  switch (option) {
    case NHWCToNCHW:
      break;
    case NHWCToNHWC4:
      return PackNHWCToNHWC4Fp32;
    case NHWCToNC4HW4:
      return PackNHWCToNC4HW4Fp32;
    case NC4HW4ToNHWC:
      break;
    case NC4HW4ToNHWC4:
      break;
    case NCHWToNHWC:
      break;
    case NCHWToNHWC4:
      break;
    case NCHWToNC4HW4:
      return PackNCHWToNC4HW4Fp32;
    case NC4HW4ToNCHW:
      break;
    case NC4HW4ToNC8HW8:
      break;
    case NC8HW8ToNC4HW4:
      break;
    default:
      break;
  }
  return nullptr;
}

LayoutConvertor LayoutTransformInt8(FormatConvertOption option, const void *src, void *dst, int batch, int plane,
                                    int channel) {
  // todo
  switch (option) {
    case NHWCToNCHW:
      break;
    case NHWCToNC4HW4:
      break;
    case NHWCToNC8HW8:
      break;
    case NHWCToNC16HW16:
      break;
    case NC4HW4ToNHWC:
      break;
    case NC8HW8ToNHWC:
      break;
    case NC16HW16ToNHWC:
      break;
    case NCHWToNHWC:
      break;
    case NCHWToNC4HW4:
      break;
    case NCHWToNC8HW8:
      break;
    case NCHWToNC16HW16:
      break;
    case NC4HW4ToNCHW:
      break;
    case NC8HW8ToNCHW:
      break;
    case NC16HW16ToNCHW:
      break;
    case NC4HW4ToNC8HW8:
      break;
    case NC4HW4ToNC16HW16:
      break;
    case NC8HW8ToNC4HW4:
      break;
    case NC16HW16ToNC4HW4:
      break;
    case NC8HW8ToNC16HW16:
      break;
    case NC16HW16ToNC8HW8:
      break;
    case OPTION_UNKNOWN:
      break;
    default:
      break;
  }
  return nullptr;
}

LayoutConvertor LayoutTransform(TypeId data_type, FormatConvertOption option, const void *src, void *dst, int batch,
                                int plane, int channel) {
  // todo
  switch (data_type) {
    case kNumberTypeInt8:
      return LayoutTransformInt8(option, src, dst, batch, plane, channel);
#ifdef ENABLE_FP16
    case kNumberTypeFloat16:
      return LayoutTransformFp16(option, src, dst, batch, plane, channel);
#endif
    case kNumberTypeFloat32:
      return LayoutTransformFp32(option, src, dst, batch, plane, channel);
    default:
      break;
  }
  return nullptr;
}
}  // namespace mindspore::kernel
