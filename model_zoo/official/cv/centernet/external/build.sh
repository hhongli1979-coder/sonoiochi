#!/usr/bin/env bash
all:
    python setup.py build_ext --inplace
    rm -rf build
