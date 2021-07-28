set(c_json_CXXFLAGS "-D_FORTIFY_SOURCE=2 -O2")
set(c_json_CFLAGS "-D_FORTIFY_SOURCE=2 -O2")
set(INCLUDE "./")
if(ENABLE_GITEE)
    MESSAGE("To Update")
    #set(REQ_URL "https://gitee.com/mirrors/JSON-for-Modern-CPP/repository/archive/v3.6.1.zip")
    #set(MD5 "5bda78ce308e6cfcf614dcf1d5ff27a7")

else()
    set(REQ_URL "https://github.com/DaveGamble/cJSON/archive/refs/tags/v1.7.14.tar.gz")
    set(MD5 "ff0557033e8374033107d40ca79bd52d")
endif()

mindspore_add_pkg(c_json
        VER 1.7.14
        HEAD_ONLY ${INCLUDE}
        URL ${REQ_URL}
        MD5 ${MD5})
include_directories(${c_json_INC})
add_library(mindspore::cjson ALIAS c_json)
