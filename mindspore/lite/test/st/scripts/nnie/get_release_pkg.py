# Copyright 2021 Huawei Technologies Co., Ltd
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
# ============================================================================
"""get release pkg api, only for nnie ci in ms-incubator"""
import datetime
from urllib.request import urlopen
from bs4 import BeautifulSoup

def get_release_pkg_url_and_version():
    """get_release_pkg_url_and_version api"""
    cur_month = datetime.date.today().strftime('%Y%m')
    cur_date = datetime.date.today().strftime('%Y%m%d')
    url = "http://mindspore-repo.csi.rnd.huawei.com/mindspore/release/mindspore/mindspore/daily/" + cur_month + "/" + cur_date
    html = urlopen(url)
    web_content = BeautifulSoup(html, 'html.parser')
    release_pkg_url = ""
    for href in web_content.find_all('a'):
        if "master" in href.get('href'):
            release_pkg_url = href.get('href')
    # get release pkg version
    x86_release_pkg_url = url + "/" + release_pkg_url + "lite/ubuntu_x86/nnie/3516D"
    x86_html = urlopen(x86_release_pkg_url)
    x86_web_content = BeautifulSoup(x86_html, 'html.parser')
    version = ""
    for href in x86_web_content.find_all('a'):
        content = href.get('href')
        if "tar.gz" in content:
            version = content.split("-")[2]
            break
    return url + "/" + release_pkg_url, version

if __name__ == "__main__":
    print(get_release_pkg_url_and_version())
