#include "src/expression/params.h"
#include <random>
#include <algorithm>
#include "include/errorcode.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore {
namespace lite {
int Params::Fill(size_t size, Mode mode) {
  std::default_random_engine engine{static_cast<unsigned int>(0)};
  std::vector<float> data(size);
  switch (mode) {
    case NORMAL: {
      std::normal_distribution<float> n{0, 1.0};
      std::generate_n(data.begin(), size, [&]() { return n(engine); });
      break;
    }
    case UNIFORM: {
      std::uniform_real_distribution<float> u{0, 1.0};
      std::generate_n(data.begin(), size, [&]() { return u(engine); });
      break;
    }
    case ZEROS:
      std::fill_n(data.begin(), size, 0.);
      break;
    case ONES:
      std::fill_n(data.begin(), size, 1.);
      break;
    case NOT_SUPPORTED:
      return RET_ERROR;
  }
  Copy(data);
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
