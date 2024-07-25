#include <bits/stdc++.h>

void MS_DbgOnStepBegin(uint32_t device_id, int step_count_num, 
                       std::vector<std::string> all_kernel_names, bool is_kbyk) {

}

void MS_DbgOnStepEnd() {
    auto ret = aclmdlFinalizeDump();
    if (ret != ACL_ERROR_NONE) {
        std::cout << "Call aclmdlFinalizeDump failed." << std::endl;
    }
}