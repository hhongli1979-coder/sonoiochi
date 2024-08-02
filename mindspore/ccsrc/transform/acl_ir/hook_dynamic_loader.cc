#include "hook_dynamic_loader.h"

MindStudioDynamicLoader& MindStudioDynamicLoader::GetInstance() {
    static MindStudioDynamicLoader instance;
    return instance;
}

bool MindStudioDynamicLoader::loadFunction(void* handle, const std::string& functionName) {
    void* func = dlsym(handle, functionName.c_str());
    if (!func) {
        std::cerr << "Could not load function: " << functionName << std::endl;
        return false;
    }
    funcMap_[functionName] = func;
    return true;
}

bool MindStudioDynamicLoader::LoadLibrary() {
    const char* libPath = std::getenv("MINDSTUDIO_TOOL_PATH");
    if (!libPath) {
        std::cerr << "MINDSTUDIO_TOOL_PATH is not set!" << std::endl;
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (handle_) {
        std::cerr << "MindStudio library already loaded!" << std::endl;
        return false;
    }
    handle_ = dlopen(libPath, RTLD_LAZY | RTLD_LOCAL);
    if (!handle_) {
        std::cerr << "Failed to load MindStudio library" << std::endl;
        return false;
    }

    for (const std::string& functionName : functionList_) {
        if (!loadFunction(handle_, functionName)) {
            std::cerr << "Failed to load so function" << std::endl;
            dlclose(handle_);
            return false;
        }
    }
    return true;
}

bool MindStudioDynamicLoader::UnloadLibrary() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!handle_) {
        std::cerr << "MindStudio library hasn't been loaded" << std::endl;
        return false;
    }
    dlclose(handle_);
    handle_ = nullptr;
    funcMap_.clear();
    return true;
}

void MS_DbgOnStepBegin(uint32_t device_id, int step_count_num, 
                       std::vector<std::string> all_kernel_names, bool is_kbyk) {
    return;
}

void MS_DbgOnStepEnd() {
    auto ret = aclmdlFinalizeDump();
    if (ret != ACL_ERROR_NONE) {
        std::cout << "Call aclmdlFinalizeDump failed." << std::endl;
    }
}