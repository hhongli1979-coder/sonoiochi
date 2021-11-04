#include "src/expression/params.h"
#include <random>
#include <algorithm>
#include "include/errorcode.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore {
namespace lite {
int Params::Fill(size_t size, Mode mode) {
  std::random_device rd{};
  std::mt19937 gen{rd()};
  data_.reserve(size);
  switch (mode) {
    case NORMAL: {
      std::normal_distribution<float> n{0, 1.0};
      for (size_t i = 0; i < size; i++) data_[i] = n(gen);
      break;
    }
    case UNIFORM: {
      std::uniform_real_distribution<float> u{0, 1.0};
      for (size_t i = 0; i < size; i++) data_[i] = u(gen);
      break;
    }
    case ZEROS:
      std::fill_n(data_.begin(), size, 0.);
      break;
    case ONES:
      std::fill_n(data_.begin(), size, 1.);
      break;
    case NOT_SUPPORTED:
      return RET_ERROR;
  }
  return RET_OK;
}

Params::Mode Params::String2Enum(std::string mode) {
  std::transform(mode.begin(), mode.end(), mode.begin(), ::tolower);
  if (mode == "normal") return NORMAL;
  if (mode == "uniform") return UNIFORM;
  if (mode == "ones") return ONES;
  if (mode == "zeors") return ZEROS;
  return NOT_SUPPORTED;
}
}  // namespace expression
}  // namespace mindspore
