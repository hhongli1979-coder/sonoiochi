if(BUILD_LITE)
    set(c_json_CFLAGS "-fstack-protector-all -Wno-maybe-uninitialized -Wno-unused-parameter \
        -fPIC -fvisibility=hidden -D_FORTIFY_SOURCE=2 -O2")
    set(c_json_CXXFLAGS "-fstack-protector-all -Wno-maybe-uninitialized -Wno-unused-parameter \
        -fPIC -fvisibility=hidden -D_FORTIFY_SOURCE=2 -O2")
else()
    if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
        set(c_json_CFLAGS "-fstack-protector-all -Wno-maybe-uninitialized -Wno-unused-parameter \
        -fPIC -fvisibility=hidden -D_FORTIFY_SOURCE=2 -O2")
        set(c_json_CXXFLAGS "-fstack-protector-all -Wno-maybe-uninitialized -Wno-unused-parameter \
        -fPIC -fvisibility=hidden -D_FORTIFY_SOURCE=2 -O2")
    elseif(${CMAKE_SYSTEM_NAME} MATCHES "Windows")
        set(c_json_CFLAGS "-fstack-protector-all -Wno-maybe-uninitialized -Wno-unused-parameter \
        -fPIC -fvisibility=hidden -D_FORTIFY_SOURCE=2 -O2")
        set(c_json_CXXFLAGS "-fstack-protector-all -Wno-maybe-uninitialized -Wno-unused-parameter \
        -fPIC -fvisibility=hidden -D_FORTIFY_SOURCE=2 -O2")
    else()
        set(c_json_CFLAGS "-fstack-protector-all -Wno-maybe-uninitialized -Wno-unused-parameter \
        -fPIC -fvisibility=hidden -D_FORTIFY_SOURCE=2 -O2")
        set(c_json_CXXFLAGS "-fstack-protector-all -Wno-maybe-uninitialized -Wno-unused-parameter \
        -fPIC -fvisibility=hidden -D_FORTIFY_SOURCE=2 -O2")
        if(NOT ENABLE_GLIBCXX)
            set(c_json_CXXFLAGS "${c_json_CXXFLAGS} -D_GLIBCXX_USE_CXX11_ABI=0")
        endif()
    endif()
endif()
set(c_json_LDFLAGS "-Wl,-z,relro,-z,now,-z,noexecstack -fpermissive")
set(_ms_tmp_CMAKE_CXX_FLAGS ${CMAKE_CXX_FLAGS})
set(CMAKE_CXX_FLAGS ${_ms_tmp_CMAKE_CXX_FLAGS})
string(REPLACE " -Wall" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
string(REPLACE " -Werror" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
set(_ms_tmp_CMAKE_CFLAGS ${CMAKE_C_FLAGS})
set(CMAKE_CFLAGS ${_ms_tmp_CMAKE_C_FLAGS})
string(REPLACE " -Wall" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
string(REPLACE " -Werror" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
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
        LIBS cjson
        URL ${REQ_URL}
        MD5 ${MD5}
        CMAKE_OPTION -DBUILD_SHARED_LIBS=OFF -DENABLE_CJSON_TEST=OFF)

include_directories(${c_json_INC})
include_directories(${c_json_INC}/cjson)
add_library(mindspore::cjson ALIAS c_json::cjson)
