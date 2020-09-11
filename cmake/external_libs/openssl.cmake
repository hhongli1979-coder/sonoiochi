mindspore_add_pkg(openssl
        VER 1.1.1g
        LIBS ssl crypto
        URL https://github.com/openssl/openssl/archive/OpenSSL_1_1_1g.tar.gz
        MD5 dd32f35dd5d543c571bc9ebb90ebe54e
        CONFIGURE_COMMAND ./config)

include_directories(${openssl_INC})

add_library(mindspore::ssl ALIAS openssl::ssl)
add_library(mindspore::crypto ALIAS openssl::crypto)
