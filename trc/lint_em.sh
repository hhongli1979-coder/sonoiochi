#!/bin/bash
MYDIR=$(pwd)/..
pushd ../mindspore/lite/test/ut/src/runtime/kernel/arm
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/include/train_*  
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/src/train/*  
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/src/ops/*_grad_* 
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/src/runtime/kernel/arm/fp32_grad/* 
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/test/ut/src/runtime/kernel/arm/fp32_grad/* 
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/tools/net_train/*
cpplint --linelength=120 --extensions=h,cpp --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/trc/utils/*
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/examples/*/src/*
cpplint --linelength=120 --extensions=h,cpp --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/java/java/app/src/main/native/runtime/train_session.cpp
popd
mdl -s markdownlint_mindspore.rb  ${MYDIR}/mindspore/lite/examples/*/*.md
pylint --rcfile=pylintrc ${MYDIR}/mindspore/lite/examples/*/model/*.py
