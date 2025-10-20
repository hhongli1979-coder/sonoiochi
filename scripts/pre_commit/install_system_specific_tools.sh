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

# get os name
uname_s=$(uname -s)
os_name=${uname_s:0:5}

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

function install_windows_codecheck_tools() {
    gem sources --add https://gems.ruby-china.com/
    gem install chef-utils -v 16.6.14 && gem install mdl
}

function install_Linux_codecheck_tool() {
    log_info "prepare to install shellcheck"
    log_info "Before this, you need to install the xz tool in advance."
    install_shellcheck_version=${1:-"v0.7.1"}
    package_shellcheck_name="shellcheck-${install_shellcheck_version}"
    
    # Download
    cd /tmp
    rm -f ${package_shellcheck_name}.linux.x86_64.tar.xz
    curl -O https://tools.mindspore.cn/tools/check/shellcheck/${package_shellcheck_name}/${package_shellcheck_name}.linux.x86_64.tar.xz
    rm -rf ${package_shellcheck_name}
    tar -xf ${package_shellcheck_name}.linux.x86_64.tar.xz
    
    # Install
    rm -f /usr/bin/shellcheck 
    mv /tmp/${package_shellcheck_name}/shellcheck /usr/bin/shellcheck
    sudo chmod 755 /usr/bin/shellcheck
    
    # Delete package
    rm -rf /tmp/${package_shellcheck_name}
    rm -f /tmp/${package_shellcheck_name}.linux.x86_64.tar.xz
}

function install_Mac_codecheck_tools() {
    # install shellcheck
    log_info "prepare to install shellcheck"
    brew install shellcheck
    brew link --overwrite shellcheck
}
if [ "$os_name" == "MINGW" ]; then # Windows
    log_info "Windows, git bash"
    install_windows_codecheck_tools
elif [ "$os_name" == "Linux" ]; then # Linux
    log_info "GNU/Linux"
    install_Linux_codecheck_tool
elif [ "$os_name" == "Darwi" ]; then # Darwin
    log_info "Mac OS X"
    install_Mac_codecheck_tools
else
    log_error "unknown os"
    exit 1
fi

# version of shellcheck
log_info "check shellcheck version"
shellcheck --version
if [ $? -eq "0" ]; then
    shellcheck_version_first=$(shellcheck -V | awk -F' ' '/^version/{print $2}' | awk -F'.' '{print $1}')
    shellcheck_version_second=$(shellcheck -V | awk -F' ' '/^version/{print $2}' | awk -F'.' '{print $2}')
    shellcheck_version_third=$(shellcheck -V | awk -F' ' '/^version/{print $2}' | awk -F'.' '{print $3}')
    if [ "$shellcheck_version_first" -le 0 ]; then
        if [ "$shellcheck_version_second" -lt 7 ]; then
            log_warning "shellcheck version less then 0.7.1, please upgrade shellcheck manually"
        elif [ "$shellcheck_version_second" -eq 7 ] && [ "$shellcheck_version_third" -lt 1 ]; then
            log_warning "shellcheck version less then 0.7.1, please upgrade shellcheck manually"
        fi
    fi
else
    log_warning "shellcheck not installed!"
fi
