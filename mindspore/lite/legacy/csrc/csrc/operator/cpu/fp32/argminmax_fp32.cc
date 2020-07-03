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

#include "argminmax_fp32.h"
#include "common_c/common.h"

using namespace std;
namespace mindspore {
namespace predict_c {
int ArgMinMaxFp32::ArgMinMaxForComm() {
  if (axis_type_ == 2) {
    out_count_ = 1;
    axis_count_ = input->GetElementSize();
    in_count_ = 1;
  } else {
    auto inputDims = input->GetDims();
    for (int i = 0; i < real_axis_; i++) {
      out_count_ = out_count_ * inputDims.at(i);
    }
    axis_count_ = inputDims.at(real_axis_);
    for (int i = real_axis_ + 1; i < input->GetNDim(); ++i) {
      in_count_ = in_count_ * inputDims.at(i);
    }
  }

  auto srcOrigin = (float *)input->GetData();
  auto dstOrigin = (float *)output->GetData();
  for (int i = 0; i < out_count_; ++i) {
    auto iptr = srcOrigin + i * axis_count_ * in_count_;
    auto optr = dstOrigin + i * in_count_;

    for (int k = 0; k < in_count_; ++k) {
      float index = 0.0f;
      float dstValue = (op_type_ == OpT_ArgMax) ? -FLT_MAX : FLT_MAX;
      for (int j = 0; j < axis_count_; ++j) {
        auto val = iptr[k + j * in_count_];
        if (op_type_ == OpT_ArgMax && val > dstValue) {
          dstValue = val;
          index = j;
        } else if (op_type_ == OpT_ArgMin && val < dstValue) {
          dstValue = val;
          index = j;
        }
      }
      optr[k] = out_max_value_ ? dstValue : index;
    }
  }
  return RET_OK;
}

int ArgMinMaxFp32::ArgMinMaxForNC4HW() {
  int in = input->Batch(), on = output->Batch();
  int iw = input->Width(), ow = output->Width();
  int ih = input->Height(), oh = output->Height();
  int ic = input->Channel(), oc = output->Channel();
  int inC4 = UP_DIV(ic, 4), outC4 = UP_DIV(oc, 4);
  int is = input->GetElementSize(), os = output->GetElementSize();
  float *in_ptr = (float *)input->GetData(), *out_ptr = (float *)output->GetData();

  if (real_axis_ == NCHW_N) {
    Vector<sortElementT> list;
    axis_count_ = in;
    in_count_ = is / in;
    out_count_ = 1;
    for (int ii = 0; ii < in_count_; ii++) {
      for (int ia = 0; ia < axis_count_; ia++) {
        list.emplace_back(iw * ih * ic * ia + ii, in_ptr[(is / in) * ia + ii]);
      }
      auto realDim = list.size();
      auto realTopK = MSMIN(top_k_, realDim);
      if (op_type_ == OpT_ArgMax) {
        partial_sort(list.begin(), list.begin() + realTopK, list.end(), compMax);
      } else {
        partial_sort(list.begin(), list.begin() + realTopK, list.end(), compMin);
      }
      if (out_max_value_) {
        // output value
        for (int ion = 0; ion < on; ion++) {
          out_ptr[os / on * ion + ii] = element_value(list[ion]);
        }
      } else {
        for (int ion = 0; ion < on; ion++) {
          out_ptr[os / on * ion + ii] = element_index(list[ion]);
        }
      }  // end out_max_value

      list.clear();
    }

  } else if (real_axis_ == NCHW_C) {
    for (int batchIndex = 0; batchIndex < in; batchIndex++) {
      auto inputPtr = in_ptr + batchIndex * is / in;
      auto outputPtr = out_ptr + batchIndex * os / on;
      auto loopCount = ih * iw;
      auto inStride = ih * iw * 4;
      auto outStride = oh * ow * 4;

      for (int curL = 0; curL < loopCount; curL++) {
        Vector<sortElementT> list;
        list.reserve(inC4 * 4);
        for (int ic = 0; ic < inC4; ic++) {
          auto inPtr = inputPtr + curL * 4 + ic * inStride;
          for (int n = 0; n < 4; n++) {
            list.emplace_back(ic * 4 + n, inPtr[n]);
          }
        }

        auto realDim = list.size();
        auto realTopK = MSMIN(top_k_, realDim);
        if (op_type_ == OpT_ArgMax) {
          partial_sort(list.begin(), list.begin() + realTopK, list.end(), compMax);
        } else {
          partial_sort(list.begin(), list.begin() + realTopK, list.end(), compMin);
        }

        if (out_max_value_) {
          // output value
          for (int oc = 0; oc < outC4; oc++) {
            auto outPtr = outputPtr + curL * 4 + outStride * oc;
            for (int n = 0; n < 4; n++) {
              outPtr[n] = element_value(list[oc * 4 + n]);
            }
          }
        } else {
          // output index
          for (int oc = 0; oc < outC4; oc++) {
            auto outPtr = outputPtr + curL * 4 + outStride * oc;
            for (int n = 0; n < 4; n++) {
              outPtr[n] = element_index(list[oc * 4 + n]);
            }
          }
        }  // end out_max_value_
      }
    }
  } else if (real_axis_ == NCHW_H) {
    for (int ib = 0; ib < in; ib++) {
      auto inb_ptr = in_ptr + is / in * ib;
      auto outb_ptr = out_ptr + os / on * ib;
      in_count_ = iw;
      axis_count_ = ih;
      out_count_ = inC4 * 4;
      Vector<sortElementT> list;
      for (int ioc = 0; ioc < out_count_; ioc++) {
        auto ic4div = ioc / 4;
        auto ic4mod = ioc % 4;
        for (int iic = 0; iic < in_count_; iic++) {
          for (int ia = 0; ia < axis_count_; ia++) {
            list.emplace_back(ia, inb_ptr[ic4div * 4 * ih * iw + 4 * iw * ia + iic * 4 + ic4mod]);
          }

          if (op_type_ == OpT_ArgMax) {
            partial_sort(list.begin(), list.begin() + top_k_, list.end(), compMax);
          } else {
            partial_sort(list.begin(), list.begin() + top_k_, list.end(), compMin);
          }

          if (out_max_value_) {
            for (int ioh = 0; ioh < oh; ioh++) {
              outb_ptr[ic4div * 4 * oh * ow + ow * 4 * ioh + 4 * iic + ic4mod] = element_value(list[ioh]);
            }
          } else {
            for (int ioh = 0; ioh < oh; ioh++) {
              outb_ptr[ic4div * 4 * oh * ow + ow * 4 * ioh + 4 * iic + ic4mod] = element_index(list[ioh]);
            }
          }
          list.clear();
        }
      }
    }
  } else {
    for (int ib = 0; ib < in; ib++) {
      auto inb_ptr = in_ptr + is / in * ib;
      auto outb_ptr = out_ptr + os / on * ib;
      axis_count_ = iw;
      Vector<sortElementT> list;
      for (int ioc = 0; ioc < inC4 * 4 * ih; ioc++) {
        int icc4div = ioc / (4 * ih), icc4mod = ioc % (4 * ih);
        int ih4div = icc4mod / 4, ih4mod = icc4mod % 4;

        auto inoc_ptr = inb_ptr + icc4div * iw * ih * 4 + ih4div * 4 * iw + ih4mod;
        auto outoc_ptr = outb_ptr + icc4div * ow * oh * 4 + ih4div * 4 * ow + ih4mod;

        for (int ia = 0; ia < axis_count_; ia++) {
          list.emplace_back(ia, inoc_ptr[ia * 4]);
        }

        if (op_type_ == OpT_ArgMax) {
          partial_sort(list.begin(), list.begin() + top_k_, list.end(), compMax);
        } else {
          partial_sort(list.begin(), list.begin() + top_k_, list.end(), compMin);
        }

        if (out_max_value_) {
          for (int iow = 0; iow < ow; iow++) {
            outoc_ptr[iow * 4] = element_value(list[iow]);
          }
        } else {
          for (int iow = 0; iow < ow; iow++) {
            outoc_ptr[iow * 4] = element_index(list[iow]);
          }
        }
        list.clear();
      }
    }
  }

  return RET_OK;
}

int ArgMinMaxFp32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  input = inputs[0];
  output = outputs[0];
  auto curFormat = input->GetFormat();
  real_axis_ = axis_ < 0 ? axis_ + input->GetNDim() : axis_;

  PreExecute(inputs, outputs, curFormat);

  if (curFormat == Format_NC4HW4 && axis_type_ == 1) {
    ArgMinMaxForNC4HW();
  } else {
    ArgMinMaxForComm();
  }

  PostExecute(inputs, outputs, curFormat);

  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore