if(MSVC)
    set(flatbuffers_CXXFLAGS "${CMAKE_CXX_FLAGS}")
    set(flatbuffers_CFLAGS "${CMAKE_CXX_FLAGS}")
    set(flatbuffers_LDFLAGS "${CMAKE_SHARED_LINKER_FLAGS}")
else()
    set(nlohmann_json373_CXXFLAGS "-D_FORTIFY_SOURCE=2 -O2")
    set(nlohmann_json373_CFLAGS "-D_FORTIFY_SOURCE=2 -O2")
endif()

if(ENABLE_GITEE)
    set(REQ_URL "https://gitee.com/mirrors/JSON-for-Modern-CPP/repository/archive/v3.7.3.zip")
    set(SHA256 "9f02aafd703623b9631c3291e81d37faee81f4256434e229b6019ecfc3afb037")
    set(INCLUDE "./include")
else()
    set(REQ_URL "https://github.com/nlohmann/json/releases/download/v3.7.3/include.zip")
    set(SHA256 "87b5884741427220d3a33df1363ae0e8b898099fbc59f1c451113f6732891014")
    set(INCLUDE "./include")
endif()

mindspore_add_pkg(nlohmann_json373
        VER 3.7.3
        HEAD_ONLY ${INCLUDE}
        URL ${REQ_URL}
        SHA256 ${SHA256})
include_directories(${nlohmann_json373_INC})
add_library(mindspore::json ALIAS nlohmann_json373)
