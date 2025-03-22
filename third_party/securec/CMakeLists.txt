if(NOT MSVC)
    if(CMAKE_SYSTEM_NAME MATCHES "Windows")
        SET(CMAKE_C_FLAGS "$ENV{CFLAGS} -fPIC -O0 -Wall -Wno-deprecated-declarations -g2 -ggdb -fno-inline-functions -fno-omit-frame-pointer -fstack-protector-all")
    else ()
        SET(CMAKE_C_FLAGS "$ENV{CFLAGS} -fPIC -O3 -Wall -Wno-deprecated-declarations -fstack-protector-all")
    endif()
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

    #add flags
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -I/usr/local/include -Werror")
endif()
if(TARGET_OHOS)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wno-unused-command-line-argument")
endif()

include_directories(./include)
add_subdirectory(src)
