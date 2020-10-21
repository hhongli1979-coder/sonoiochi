#!/bin/bash
MYDIR=$(pwd)/..
pushd ../mindspore/lite/test/ut/src/runtime/kernel/arm
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/include/train_*  
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/src/train/*  
#cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/nnacl/fp32_grad/* 
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/src/ops/*_grad_* 
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/src/runtime/kernel/arm/fp32_grad/* 
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/test/ut/src/runtime/kernel/arm/fp32_grad/* 
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/tools/net_train/*
#cppcheck --language=c++ ${MYDIR}/mindspore/lite/src/train/*
#cppcheck --language=c++ ${MYDIR}/mindspore/lite/src/runtime/kernel/arm/fp32_grad/*
popd
