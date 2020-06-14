# Copyright 2020 Huawei Technologies Co., Ltd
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
"""load checkpoint file from url"""
import os
import hashlib
from urllib.request import urlretrieve

def get_weights_file(url, ckpt_name, md5, savepath='./'):
    """
    get checkpoint weight from giving url.
    
    Args:
       url(string): checkpoint tar.gz url path.
       ckpt_name(string): return checkpoint file name.
       md5(string): checkpoint file md5.
       savepath(string): checkpoint download save path.

    Returns:
       string.
    """
    def reporthook(a, b, c):
        percent = a * b * 100.0 / c
        show_str = ('[%%-%ds]' % 70) % (int(percent*80)*'#')
        print("\rdownloading:", show_str, " %5.1f%%" % (percent), end="")

    def md5sum(file_name, md5):
        fp = open(file_name, 'rb')
        content = fp.read()
        fp.close()
        m = hashlib.md5()
        m.update(content.encode('utf-8'))
        download_md5 = m.hexdigest()
        if download_md5 == md5:
            return True
        else:
            return False
    
    ckpt_name = os.path.basename(ckpt_name)
    # identify file exist or not
    file_path = os.path.join(savepath, ckpt_name)
    if os.path.isfile(file_path):
        if md5sum(file_path, md5):
            print('File already exsits!')
            return file_path
    
    # download the checkpoint file
    print('Downloading data from {} to {}'.format(url, file_path))
    try:
        urlretrieve(url, file_path, reporthook=reporthook)
    except HTTPError as e:
        raise Exception(e.code, e.msg, url)
    except URLError as e:
        raise Exception(e.errno, e.reason, url)
    print('\nDownload finished!')

    # untar file_path
    
    
    # get the file size
    file_path = os.path.join(savepath, ckpt_name)    
    filesize = os.path.getsize(file_path)
    # turn the file size to Mb format
    print('File size = %.2f Mb' % (filesize/1024/1024))
    return file_path
