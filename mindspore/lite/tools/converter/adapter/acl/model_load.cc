//
// Created by zhengyuanhua on 2021/12/22.
//

#include "model_load.h"
#include "acl/acl.h"
#include "acl/acl_mdl.h"
#include "acl/acl_rt.h"

namespace mindspore {
namespace opt {
STATUS CreateAippInputs(const FuncGraphPtr &func_graph, const Buffer &om_data, AnfNodePtrList *aipp_inputs) {
  MS_LOG(DEBUG) << "Get aipp input from om model.";
  auto acl_env = kernel::acl::AclEnvGuard::GetAclEnv("");
  if (acl_env == nullptr) {
    MS_LOG(ERROR) << "Acl init failed.";
    return lite::RET_ERROR;
  }
  uint32_t model_id;
  auto acl_ret = aclmdlLoadFromMem(om_data.Data(), om_data.DataSize(), &model_id);
  if (acl_ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "Call aclmdlLoadFromMem failed, ret = " << acl_ret;
    return lite::RET_ERROR;
  }
  auto model_desc = aclmdlCreateDesc();
  if (model_desc == nullptr) {
    MS_LOG(ERROR) << "Create acl model desc failed.";
    return lite::RET_ERROR;
  }
  size_t input_size = aclmdlGetNumInputs(model_desc);
  std::vector<std::vector<int64_t>> aipp_shape;
  MS_LOG(INFO) << "input_size = " << input_size;
  for (size_t i = 0; i < input_size; ++i) {
    aclmdlIODims dims;
    auto ret = aclmdlGetInputDims(model_desc, i, &dims);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Get input shape failed, ret = " << ret;
      return lite::RET_ERROR;
    }
    std::vector<int64_t> shape(dims.dims, dims.dims + dims.dimCount);
    aipp_shape.push_back(shape);
  }

  for (int i = 0; i < input_size; i++) {
    ParameterPtr om_parameter = func_graph->add_parameter();
    om_parameter->set_name("aipp" + std::to_string(i));
    auto type_ptr = TypeIdToType(kNumberTypeUInt8);
    auto abstract_tensor = std::make_shared<abstract::AbstractTensor>(type_ptr, aipp_shape[i]);
    om_parameter->set_abstract(abstract_tensor);
    om_parameter->set_default_param(nullptr);
    (*aipp_inputs).emplace_back(om_parameter);
  }
  auto ret = aclmdlUnload(model_id);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "Unload model failed, ret = " << ret;
    return lite::RET_ERROR;
  }
  ret = aclmdlDestroyDesc(model_desc);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "Destroy model desc failed, ret = " << ret;
    return lite::RET_ERROR;
  }
  return lite::RET_OK;
}
}
}
