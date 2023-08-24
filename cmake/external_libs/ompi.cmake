if(ENABLE_GITEE)
    set(REQ_URL "https://download.open-mpi.org/release/open-mpi/v4.0/openmpi-4.0.3.tar.gz")
    set(SHA256 "6346bf976001ad274c7e018d6cc35c92bbb9426d8f7754fac00a17ea5ac8eebc")
else()
    set(REQ_URL "https://download.open-mpi.org/release/open-mpi/v4.0/openmpi-4.0.3.tar.gz")
    set(SHA256 "6346bf976001ad274c7e018d6cc35c92bbb9426d8f7754fac00a17ea5ac8eebc")
endif()

set(ompi_CXXFLAGS "-D_FORTIFY_SOURCE=2 -O2")
mindspore_add_pkg(ompi
        VER 4.1.4
        LIBS mpi
        URL ${REQ_URL}
        SHA256 ${SHA256}
        PRE_CONFIGURE_COMMAND ${PRE_CONFIGURE_CMD}
        CONFIGURE_COMMAND ./configure --disable-mpi-fortran)
include_directories(${ompi_INC})
add_library(mindspore::ompi ALIAS ompi::mpi)
