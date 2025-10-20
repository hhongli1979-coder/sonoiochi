#!/bin/bash
# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Color output
readonly RED='\033[0;31m'
readonly GREEN='\033[0;32m'
readonly YELLOW='\033[1;33m'
readonly BLUE='\033[0;34m'
readonly NC='\033[0m' # No Color

# Logging functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $*"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $*" >&2
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $*" >&2
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $*"
}

# confirm installed python3/pip
which python || (log_error "Please install 'python' first" && return 1)
if [ $? -eq "1" ]; then
    exit 1
fi
available_py_version=(3.9 3.10 3.11)
PYTHON_VERSION=$(python --version | awk -F' ' '{print $2}')
if [[ $PYTHON_VERSION == "" ]]; then
    log_error "python version is 2.x, but available versions are [${available_py_version[*]}]."
    exit 1
fi
PYTHON_VERSION=$(python -c "import sys; print('.'.join(str(x) for x in sys.version_info[:2]))")
if [[ " ${available_py_version[*]} " != *" $PYTHON_VERSION "* ]]; then
    log_error "python version is '$PYTHON_VERSION', but available versions are [${available_py_version[*]}]."
    exit 1
fi
which pip || (log_error "Please install 'pip' first" && return 1)
if [ $? -eq "1" ]; then
    exit 1
fi
# cmakelint
log_info "prepare to install cmakelint"
pip install --upgrade --force-reinstall cmakelint
# codespell
log_info "prepare to install codespell"
pip install --upgrade --force-reinstall codespell
# cpplint
log_info "prepare to install cpplint"
pip install --upgrade --force-reinstall cpplint
# lizard
log_info "prepare to install lizard"
pip install --upgrade --force-reinstall lizard
# pylint
log_info "prepare to install pylint"
pip install pylint==3.3.7
# clang-format
log_info "prepare to install clang-format"
pip install clang-format==18.1.8
clang_format_path=$(pip show clang-format 2>/dev/null | grep -i '^Location:' | cut -d' ' -f2-)
if [[ -n "$clang_format_path" && -f "$clang_format_path/clang_format/data/bin/clang-format" ]]; then
    sudo ln -sf "$clang_format_path/clang_format/data/bin/clang-format" /usr/bin/clang-format
    log_info "Symbolic link created successfully"
else
    log_error "Error: clang-format binary not found in expected location"
fi
# check version
log_info "check cmakelint version"
cmakelint --version || log_warning "cmakelint not installed!"
log_info "check codespell version"
codespell --version || log_warning "codespell not installed!"
log_info "check cpplint version"
cpplint --version || log_warning "cpplint not installed!"
log_info "check lizard version"
lizard --version || log_warning "lizard not installed!"
log_info "check pylint version"
pylint --version || log_warning "pylint not installed!"
log_info "check clang-format version"
clang-format --version || log_warning "clang-format not installed!"
log_success "Code check tools installation completed successfully"