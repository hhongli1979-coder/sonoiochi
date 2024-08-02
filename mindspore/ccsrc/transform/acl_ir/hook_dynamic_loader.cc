#include "hook_dynamic_loader.h"

HookDynamicLoader& HookDynamicLoader::GetInstance() {
    static HookDynamicLoader instance;
    return instance;
}

bool HookDynamicLoader::loadFunction(void* handle, const std::string& functionName) {
    void* func = dlsym(handle, functionName.c_str());
    if (!func) {
        std::cerr << "Could not load function: " << functionName << std::endl;
        return false;
    }
    funcMap_[functionName] = func;
    return true;
}

bool HookDynamicLoader::LoadLibrary() {
    const char* libPath = std::getenv("Hook_TOOL_PATH");
    if (!libPath) {
        std::cerr << "Hook_TOOL_PATH is not set!" << std::endl;
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (handle_) {
        std::cerr << "Hook library already loaded!" << std::endl;
        return false;
    }
    handle_ = dlopen(libPath, RTLD_LAZY | RTLD_LOCAL);
    if (!handle_) {
        std::cerr << "Failed to load Hook library" << std::endl;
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

bool HookDynamicLoader::UnloadLibrary() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!handle_) {
        std::cerr << "Hook library hasn't been loaded" << std::endl;
        return false;
    }
    dlclose(handle_);
    handle_ = nullptr;
    funcMap_.clear();
    return true;
}

void* HookDynamicLoader::GetHooker(std::string funcName) {
    auto iter = funcMap_.find(funcName);
    if (iter == funcMap_.end()) {
        return nullptr;
    }
    return iter->second;
}