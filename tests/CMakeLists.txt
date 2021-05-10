#add flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-sign-compare")

if(ENABLE_TESTCASES)
    add_subdirectory(ut)
elseif(ENABLE_CPP_ST)
    add_subdirectory(st/cpp)
    if(ENABLE_ACL)
        add_subdirectory(st/model_zoo_tests/ascend310_infer)
    endif()
endif()
