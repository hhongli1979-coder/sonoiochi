#include "user_kernel_register.h"
#include "schema/ops_generated.h"

using mindspore::schema::PrimitiveType_Custom;

namespace mindspore::lite::micro {

REG_USER_KERNEL(kARM32A, kNumberTypeInt8, PrimitiveType_Custom, my_custom.h, CustomOpRun, mycustom)
REG_USER_KERNEL(kARM32A, kNumberTypeUInt8, PrimitiveType_Custom, my_custom.h, CustomOpRun, mycustom)
REG_USER_KERNEL(kARM32A, kNumberTypeFloat32, PrimitiveType_Custom, my_custom.h, CustomOpRun, mycustom)

}