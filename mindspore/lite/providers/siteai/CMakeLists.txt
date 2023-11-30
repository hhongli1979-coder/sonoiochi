cmake_minimum_required(VERSION 3.12)
project(SiteAi)
#message("Hello, this is SiteAi!!!")

##disable external libs
set_property(GLOBAL PROPERTY MSLITE_DEPS_PYBIND11 off)
set_property(GLOBAL PROPERTY MSLITE_DEPS_ROBIN_HOOD_HASHING off)
set_property(GLOBAL PROPERTY MSLITE_DEPS_EIGEN off)
set_property(GLOBAL PROPERTY MSLITE_DEPS_MKLDNN off)
set_property(GLOBAL PROPERTY MSLITE_DEPS_LIBEVENT off)
set_property(GLOBAL PROPERTY MSLITE_DEPS_OPENSSL off)
set_property(GLOBAL PROPERTY MSLITE_DEPS_CMSIS off)

##enable prune simplest cloud inferenc
set_property(GLOBAL PROPERTY MSLITE_SIMPLEST_CLOUD_INFERENCE on)
set_property(GLOBAL PROPERTY MSLITE_MINDDATA_IMPLEMENT "off")
set_property(GLOBAL PROPERTY MSLITE_ENABLE_OPENCV off)