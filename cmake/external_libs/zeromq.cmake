if (ENABLE_GITEE)
    set(REQ_URL "https://gitee.com/mirrors/libzmqsource/repository/archive/v4.3.2.tar.gz")
    set(MD5 "40d6ff65bf4e2e11712aa6d99e3169f4")
else()
    set(REQ_URL "https://github.com/zeromq/libzmq/archive/v4.3.2.tar.gz")
    set(MD5 "d9001b15044d49a57cef02d8890181a3")
endif ()

mindspore_add_pkg(zeromq
        VER  4.3.2
        HEAD_ONLY ./
        URL  ${REQ_URL}
        MD5  ${MD5})
