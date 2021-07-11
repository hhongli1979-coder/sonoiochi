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
# ==============================================================================
import mindspore.dataset as ds

FILE_DIR = '../data/dataset/testAGNEWS/'


def test_agnews_dataset_basic():
    """
    Test AGNEWS with repeat, skip and so on
    """

    buffer = []
    data = ds.AGNEWSDataset(FILE_DIR, usage='all', shuffle=False)
    data = data.repeat(2)
    data = data.skip(2)
    for d in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        buffer.append(d)
    assert len(buffer) == 8


def test_agnews_dataset_one_file():
    data = ds.AGNEWSDataset(FILE_DIR, usage='test', shuffle=False)
    buffer = []
    for d in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        buffer.append(d)
    assert len(buffer) == 2


def test_agnews_dataset_all_file():
    buffer = []
    data = ds.AGNEWSDataset(FILE_DIR, usage='all', shuffle=False)
    for d in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        buffer.append(d)
    assert len(buffer) == 5


def test_agnews_dataset_num_samples():
    data = ds.AGNEWSDataset(FILE_DIR, usage='all', shuffle=False)
    count = 0
    for _ in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        count += 1
    assert count == 5


def test_agnews_dataset_distribution():
    data = ds.AGNEWSDataset(FILE_DIR, usage='test', shuffle=False, num_shards=2, shard_id=0)
    count = 0
    for _ in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        count += 1
    assert count == 1


def test_agnews_dataset_quoted():
    data = ds.AGNEWSDataset(FILE_DIR, usage='test', shuffle=False)
    buffer = []
    for d in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        buffer.extend([d['col1'].item().decode("utf8"),
                       d['col2'].item().decode("utf8"),
                       d['col3'].item().decode("utf8")])
    assert buffer == ["3", "Fears for T N pension after talks",
                      "Unions representing workers at Turner   Newall say they are 'disappointed' after talks with "
                      "stricken parent firm "
                      "Federal Mogul.", "4", "Nokia To Expand On-Device Storage Options",
                      "&lt;a href=\"http://news.com.com/NokiajoinsSecureDigitalindustrygroup/2100-1039_3-5365922."
                      "html\"&gt;Nokia joins "
                      "Secure Digital industry group&lt;/a&gt; &lt;font size=-1 color=#6f6f6f&gt;&lt;nobr&gt;CNET "
                      "News.com&lt;/nobr&gt;"]


def test_agnews_dataset_header():
    data = ds.AGNEWSDataset(FILE_DIR, usage='test', shuffle=False)
    buffer = []
    for d in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        buffer.extend([d['col1'].item().decode("utf8"),
                       d['col2'].item().decode("utf8"),
                       d['col3'].item().decode("utf8")])
    assert buffer == ["3", "Fears for T N pension after talks",
                      "Unions representing workers at Turner   Newall say they are 'disappointed' after talks "
                      "with stricken parent firm "
                      "Federal Mogul.", "4", "Nokia To Expand On-Device Storage Options",
                      "&lt;a href=\"http://news.com.com/NokiajoinsSecureDigitalindustrygroup/2100-1039_3-5365922."
                      "html\"&gt;Nokia joins "
                      "Secure Digital industry group&lt;/a&gt; &lt;font size=-1 color=#6f6f6f&gt;&lt;nobr&gt;CNET "
                      "News.com&lt;/nobr&gt;"]


def test_agnews_dataset_size():
    data = ds.AGNEWSDataset(FILE_DIR, usage='test', shuffle=False)
    assert data.get_dataset_size() == 2


def test_agnews_dataset_exception():
    def exception_func(item):
        raise Exception("Error occur!")

    try:
        data = ds.AGNEWSDataset(FILE_DIR, usage='test', shuffle=False)
        data = data.map(operations=exception_func, input_columns=["col1"], num_parallel_workers=1)
        for _ in data.__iter__():
            pass
        assert False
    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(e)

    try:
        data = ds.AGNEWSDataset(FILE_DIR, usage='test', shuffle=False)
        data = data.map(operations=exception_func, input_columns=["col2"], num_parallel_workers=1)
        for _ in data.__iter__():
            pass
        assert False
    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(e)

    try:
        data = ds.AGNEWSDataset(FILE_DIR, usage='test', shuffle=False)
        data = data.map(operations=exception_func, input_columns=["col3"], num_parallel_workers=1)
        for _ in data.__iter__():
            pass
        assert False
    except RuntimeError as e:
        assert "map operation: [PyFunc] failed. The corresponding data files" in str(e)


if __name__ == "__main__":
    test_agnews_dataset_basic()
    test_agnews_dataset_one_file()
    test_agnews_dataset_all_file()
    test_agnews_dataset_num_samples()
    test_agnews_dataset_distribution()
    test_agnews_dataset_quoted()
    test_agnews_dataset_header()
    test_agnews_dataset_size()
    test_agnews_dataset_exception()
