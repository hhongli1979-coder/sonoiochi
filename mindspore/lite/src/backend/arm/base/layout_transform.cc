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
void LayoutTransformFp16(FormatConvertOption option, const float16_t *src, float16_t *dst, int batch, int plane,
                         int channel) {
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
}
#endif
void LayoutTransformFp32(FormatConvertOption option, const float *src, float *dst, int batch, int plane, int channel) {
  switch (option) {
    case NHWCToNCHW:
      break;
    case NHWCToNC4HW4:
      PackNHWCToC4Fp32(src, dst, batch, plane, channel);
      break;
    case NC4HW4ToNHWC:
      break;
    case NCHWToNHWC:
      break;
    case NCHWToNC4HW4:
      PackNCHWToC4Fp32(src, dst, batch, plane, channel);
      break;
    case NC4HW4ToNCHW:
      break;
    case NC4HW4ToNC8HW8:
      break;
    case NC8HW8ToNC4HW4:
      break;
    default:
      break;
  }
}

void LayoutTransformInt8(FormatConvertOption option, const int8_t *src, int8_t *dst, int batch, int plane,
                         int channel) {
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
}
}  // namespace mindspore::kernel
