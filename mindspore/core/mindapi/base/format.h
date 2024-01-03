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

#ifndef MINDSPORE_CORE_MINDAPI_BASE_FORMAT_H_
#define MINDSPORE_CORE_MINDAPI_BASE_FORMAT_H_

#include <cstdint>
#include <vector>
#include <string>

namespace mindspore {
enum Format : int64_t {
  DEFAULT_FORMAT = -1,
  NCHW = 0,
  NHWC = 1,
  NHWC4 = 2,
  HWKC = 3,
  HWCK = 4,
  KCHW = 5,
  CKHW = 6,
  KHWC = 7,
  CHWK = 8,
  HW = 9,
  HW4 = 10,
  NC = 11,
  NC4 = 12,
  NC4HW4 = 13,
  NCDHW = 14,
  NWC = 15,
  NCW = 16,
  NDHWC = 17,
  NC8HW8 = 18,
  FRACTAL_NZ = 19,
  ND = 20,         // Nd Tensor
  NC1HWC0 = 21,    // NC1HWC0
  FRACTAL_Z = 22,  // FRACTAL_Z
  NC1C0HWPAD = 23,
  NHWC1C0 = 24,
  FSR_NCHW = 25,
  FRACTAL_DECONV = 26,
  C1HWNC0 = 27,
  FRACTAL_DECONV_TRANSPOSE = 28,
  FRACTAL_DECONV_SP_STRIDE_TRANS = 29,
  NC1HWC0_C04 = 30,    // NC1HWC0, C0 is 4
  FRACTAL_Z_C04 = 31,  // FRACZ, C0 is 4
  CHWN = 32,
  FRACTAL_DECONV_SP_STRIDE8_TRANS = 33,
  HWCN = 34,
  NC1KHKWHWC0 = 35,  // KH,KW kernel h& kernel w maxpooling max output format
  BN_WEIGHT = 36,
  FILTER_HWCK = 37,  // filter input tensor format
  LOOKUP_LOOKUPS = 38,
  LOOKUP_KEYS = 39,
  LOOKUP_VALUE = 40,
  LOOKUP_OUTPUT = 41,
  LOOKUP_HITS = 42,
  C1HWNCoC0 = 43,
  MD = 44,
  FRACTAL_ZZ = 45,
  DHWCN = 46,  // 3D filter input tensor format
  NDC1HWC0 = 47,
  FRACTAL_Z_3D = 48,
  CN = 49,
  DHWNC = 50,
  FRACTAL_Z_3D_TRANSPOSE = 51,  // 3D filter(transpose) input tensor format
  FRACTAL_ZN_LSTM = 52,
  FRACTAL_Z_G = 53,
  ND_RNN_BIAS = 54,
  FRACTAL_ZN_RNN = 55,
  NYUV = 56,
  NYUV_A = 57,
  NCL = 58,
  NUM_OF_FORMAT = 59,
};

inline const std::vector<std::string> &GetFormatNames() {
  static std::vector<std::string> names = {
    "NCHW",                             // 0
    "NHWC",                             // 1
    "NHWC4",                            // 2
    "HWKC",                             // 3
    "HWCK",                             // 4
    "KCHW",                             // 5
    "CKHW",                             // 6
    "KHWC",                             // 7
    "CHWK",                             // 8
    "HW",                               // 9
    "HW4",                              // 10
    "NC",                               // 11
    "NC4",                              // 12
    "NC4HW4",                           // 13
    "NCDHW",                            // 14
    "NWC",                              // 15
    "NCW",                              // 16
    "NDHWC",                            // 17
    "NC8HW8",                           // 18
    "FRACTAL_NZ",                       // 19
    "ND",                               // 20
    "NC1HWC0",                          // 21
    "FRACTAL_Z",                        // 22
    "NC1C0HWPAD",                       // 23
    "NHWC1C0",                          // 24
    "FSR_NCHW",                         // 25
    "FRACTAL_DECONV",                   // 26
    "C1HWNC0",                          // 27
    "FRACTAL_DECONV_TRANSPOSE",         // 28
    "FRACTAL_DECONV_SP_STRIDE_TRANS",   // 29
    "NC1HWC0_C04",                      // 30
    "FRACTAL_Z_C04",                    // 31
    "CHWN",                             // 32
    "FRACTAL_DECONV_SP_STRIDE8_TRANS",  // 33
    "HWCN",                             // 34
    "NC1KHKWHWC0",                      // 35
    "BN_WEIGHT",                        // 36
    "FILTER_HWCK",                      // 37
    "LOOKUP_LOOKUPS",                   // 38
    "LOOKUP_KEYS",                      // 39
    "LOOKUP_VALUE",                     // 40
    "LOOKUP_OUTPUT",                    // 41
    "LOOKUP_HITS",                      // 42
    "C1HWNCoC0",                        // 43
    "MD",                               // 44
    "FRACTAL_ZZ",                       // 45
    "DHWCN",                            // 46
    "NDC1HWC0",                         // 47
    "FRACTAL_Z_3D",                     // 48
    "CN",                               // 49
    "DHWNC",                            // 50
    "FRACTAL_Z_3D_TRANSPOSE",           // 51
    "FRACTAL_ZN_LSTM",                  // 52
    "FRACTAL_Z_G",                      // 53
    "ND_RNN_BIAS",                      // 54
    "FRACTAL_ZN_RNN",                   // 55
    "NYUV",                             // 56
    "NYUV_A",                           // 57
    "NCL",                              // 58
  };
  return names;
}

inline std::string FormatEnumToString(mindspore::Format format) {
  const auto &names = GetFormatNames();
  if (format == mindspore::Format::DEFAULT_FORMAT) {
    return "DefaultFormat";
  }
  if (format < mindspore::NCHW || format >= mindspore::NUM_OF_FORMAT) {
    return "";
  }
  return names[format];
}
}  // namespace mindspore
#endif  // MINDSPORE_CORE_MINDAPI_BASE_FORMAT_H_
