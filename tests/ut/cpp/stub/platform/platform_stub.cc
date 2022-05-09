#include "common/util/platform_info.h"

namespace fe {
PlatformInfoManager::PlatformInfoManager(){}
PlatformInfoManager::~PlatformInfoManager(){}
PlatformInfoManager &PlatformInfoManager::Instance(){
    static fe::PlatformInfoManager instance;
    return instance;
}
uint32_t PlatformInfoManager::GetPlatformInfoWithOutSocVersion(PlatformInfo &platform_info,OptionalInfo &opti_compilation_info){return 0;}
uint32_t PlatformInfoManager::InitializePlatformInfo(){return 0;}
uint32_t PlatformInfoManager::GetPlatformInfo(const std::string SoCVersion,PlatformInfo &platform_info,OptionalInfo &opti_compilation_info){return 0;}
void PlatformInfoManager::SetOptionalCompilationInfo(OptionalInfo &opti_compilation_info){}
}
