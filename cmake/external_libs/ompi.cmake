if(ENABLE_GITEE)
    set(REQ_URL "https://gitee.com/mirrors/ompi/repository/archive/v5.0.3.tar.gz")
    set(SHA256 "d362e6f0eb73b43e076420ec7abbfabaf403e89f72dd1f812b19d62bf2487846")
    set(PRE_CONFIGURE_CMD "./autogen.pl")
else()
    set(REQ_URL "https://download.open-mpi.org/release/open-mpi/v5.0/openmpi-5.0.3.tar.gz")
    set(SHA256 "3e12160dd1d6f5cd8897bbab63a05fb9223a1e20a1726db23607aac25dc1aa19")
    set(PRE_CONFIGURE_CMD "")
endif()

set(ompi_CXXFLAGS "-D_FORTIFY_SOURCE=2 -O2")
mindspore_add_pkg(ompi
        VER 5.0.3
        LIBS mpi
        URL ${REQ_URL}
        SHA256 ${SHA256}
        PRE_CONFIGURE_COMMAND ${PRE_CONFIGURE_CMD}
        CONFIGURE_COMMAND ./configure --disable-mpi-fortran)
include_directories(${ompi_INC})
add_library(mindspore::ompi ALIAS ompi::mpi)