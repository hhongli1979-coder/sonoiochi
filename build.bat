@echo off
@title mindspore_build
 
SET BASEPATH=%CD%
 
IF NOT EXIST %BASEPATH%/build (
         md "build"
         )
 
cd %BASEPATH%/build
SET BUILD_PATH=%CD%
 
IF NOT EXIST %BUILD_PATH%/mindspore (
         md "mindspore"
         )
 
cd %CD%/mindspore
 
cmake -DCMAKE_BUILD_TYPE=Release -DENABLE_CPU=ON -DENABLE_MINDDATA=ON -DUSE_GLOG=ON -G "CodeBlocks - MinGW Makefiles" ../..
 
cmake --build . --target all -- -j6
 
cd %BASEPATH%
