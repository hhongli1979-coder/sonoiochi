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
import pytest
import mindspore.dataset as ds
from mindspore import log as logger
from util import config_get_set_num_parallel_workers, config_get_set_seed


FILE_DIR = '../data/dataset/testPennTreebank/'


def test_penn_treebank_dataset_one_file():
    data = ds.PennTreebankDataset(FILE_DIR, usage='test')
    count = 0
    for i in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        logger.info("{}".format(i["text"]))
        count += 1
    assert count == 3


def test_penn_treebank_dataset_all_file():
    data = ds.PennTreebankDataset(FILE_DIR, usage='all')
    count = 0
    for i in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        logger.info("{}".format(i["text"]))
        count += 1
    assert count == 9


def test_penn_treebank_dataset_num_samples_none():
    # Do not provide a num_samples argument, so it would be None by default
    data = ds.PennTreebankDataset(FILE_DIR, usage='all')
    count = 0
    for i in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        logger.info("{}".format(i["text"]))
        count += 1
    assert count == 9


def test_penn_treebank_dataset_shuffle_false4():
    original_num_parallel_workers = config_get_set_num_parallel_workers(4)
    original_seed = config_get_set_seed(987)
    data = ds.PennTreebankDataset(FILE_DIR, usage='all' ,shuffle=False)
    count = 0
    line = [" no it was n't black monday ",
            " aer banknote berlitz calloway centrust cluett fromstein gitano guterman hydro-quebec ipo kia memotec mlx nahb punts rake regatta rubens sim snack-food ssangyong swapo wachter ",
            " consumers may want to move their telephones a little closer to the tv set ",
            " but while the new york stock exchange did n't fall apart friday as the dow jones industrial average plunged N points most of it in the final hour it barely managed to stay this side of chaos ",
            " pierre <unk> N years old will join the board as a nonexecutive director nov. N ",
            " <unk> <unk> watching abc 's monday night football can now vote during <unk> for the greatest play in N years from among four or five <unk> <unk> ",
            " some circuit breakers installed after the october N crash failed their first test traders say unable to cool the selling panic in both stocks and futures ",
            " mr. <unk> is chairman of <unk> n.v. the dutch publishing group ",
            " two weeks ago viewers of several nbc <unk> consumer segments started calling a N number for advice on various <unk> issues "]
    for i in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        strs = i["text"].item().decode("utf8")
        assert strs == line[count]
        count += 1
    assert count == 9
    # Restore configuration
    ds.config.set_num_parallel_workers(original_num_parallel_workers)
    ds.config.set_seed(original_seed)


def test_penn_treebank_dataset_shuffle_false1():
    original_num_parallel_workers = config_get_set_num_parallel_workers(1)
    original_seed = config_get_set_seed(987)
    data = ds.PennTreebankDataset(FILE_DIR, usage='all', shuffle=False)
    count = 0
    line = [" no it was n't black monday ",
            " but while the new york stock exchange did n't fall apart friday as the dow jones industrial average plunged N points most of it in the final hour it barely managed to stay this side of chaos ",
            " some circuit breakers installed after the october N crash failed their first test traders say unable to cool the selling panic in both stocks and futures ",
            " aer banknote berlitz calloway centrust cluett fromstein gitano guterman hydro-quebec ipo kia memotec mlx nahb punts rake regatta rubens sim snack-food ssangyong swapo wachter ",
            " pierre <unk> N years old will join the board as a nonexecutive director nov. N ",
            " mr. <unk> is chairman of <unk> n.v. the dutch publishing group ",
            " consumers may want to move their telephones a little closer to the tv set ",
            " <unk> <unk> watching abc 's monday night football can now vote during <unk> for the greatest play in N years from among four or five <unk> <unk> ",
            " two weeks ago viewers of several nbc <unk> consumer segments started calling a N number for advice on various <unk> issues "]
    for i in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        strs = i["text"].item().decode("utf8")
        assert strs == line[count]
        count += 1
    assert count == 9
    # Restore configuration
    ds.config.set_num_parallel_workers(original_num_parallel_workers)
    ds.config.set_seed(original_seed)


def test_penn_treebank_dataset_shuffle_files4():
    original_num_parallel_workers = config_get_set_num_parallel_workers(4)
    original_seed = config_get_set_seed(135)
    data = ds.PennTreebankDataset(FILE_DIR, usage='all' ,shuffle=ds.Shuffle.FILES)
    count = 0
    line = [" consumers may want to move their telephones a little closer to the tv set ",
            " aer banknote berlitz calloway centrust cluett fromstein gitano guterman hydro-quebec ipo kia memotec mlx nahb punts rake regatta rubens sim snack-food ssangyong swapo wachter ",
            " no it was n't black monday ",
            " <unk> <unk> watching abc 's monday night football can now vote during <unk> for the greatest play in N years from among four or five <unk> <unk> ",
            " pierre <unk> N years old will join the board as a nonexecutive director nov. N ",
            " but while the new york stock exchange did n't fall apart friday as the dow jones industrial average plunged N points most of it in the final hour it barely managed to stay this side of chaos ",
            " two weeks ago viewers of several nbc <unk> consumer segments started calling a N number for advice on various <unk> issues ",
            " mr. <unk> is chairman of <unk> n.v. the dutch publishing group ",
            " some circuit breakers installed after the october N crash failed their first test traders say unable to cool the selling panic in both stocks and futures "]
    for i in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        strs = i["text"].item().decode("utf8")
        assert strs == line[count]
        count += 1
    assert count == 9
    # Restore configuration
    ds.config.set_num_parallel_workers(original_num_parallel_workers)
    ds.config.set_seed(original_seed)


def test_penn_treebank_dataset_shuffle_files1():
    original_num_parallel_workers = config_get_set_num_parallel_workers(1)
    original_seed = config_get_set_seed(135)
    data = ds.PennTreebankDataset(FILE_DIR, usage='all', shuffle=ds.Shuffle.FILES)
    count = 0
    line = [" consumers may want to move their telephones a little closer to the tv set ",
            " <unk> <unk> watching abc 's monday night football can now vote during <unk> for the greatest play in N years from among four or five <unk> <unk> ",
            " two weeks ago viewers of several nbc <unk> consumer segments started calling a N number for advice on various <unk> issues ",
            " aer banknote berlitz calloway centrust cluett fromstein gitano guterman hydro-quebec ipo kia memotec mlx nahb punts rake regatta rubens sim snack-food ssangyong swapo wachter ",
            " pierre <unk> N years old will join the board as a nonexecutive director nov. N ",
            " mr. <unk> is chairman of <unk> n.v. the dutch publishing group ",
            " no it was n't black monday ",
            " but while the new york stock exchange did n't fall apart friday as the dow jones industrial average plunged N points most of it in the final hour it barely managed to stay this side of chaos ",
            " some circuit breakers installed after the october N crash failed their first test traders say unable to cool the selling panic in both stocks and futures "]
    for i in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        strs = i["text"].item().decode("utf8")
        assert strs == line[count]
        count += 1
    assert count == 9
    # Restore configuration
    ds.config.set_num_parallel_workers(original_num_parallel_workers)
    ds.config.set_seed(original_seed)


def test_penn_treebank_dataset_shuffle_global4():
    original_num_parallel_workers = config_get_set_num_parallel_workers(4)
    original_seed = config_get_set_seed(246)
    data = ds.PennTreebankDataset(FILE_DIR, usage='all', shuffle=ds.Shuffle.GLOBAL)
    count = 0
    line = [" two weeks ago viewers of several nbc <unk> consumer segments started calling a N number for advice on various <unk> issues ",
            " aer banknote berlitz calloway centrust cluett fromstein gitano guterman hydro-quebec ipo kia memotec mlx nahb punts rake regatta rubens sim snack-food ssangyong swapo wachter ",
            " but while the new york stock exchange did n't fall apart friday as the dow jones industrial average plunged N points most of it in the final hour it barely managed to stay this side of chaos ",
            " no it was n't black monday ",
            " consumers may want to move their telephones a little closer to the tv set ",
            " <unk> <unk> watching abc 's monday night football can now vote during <unk> for the greatest play in N years from among four or five <unk> <unk> ",
            " some circuit breakers installed after the october N crash failed their first test traders say unable to cool the selling panic in both stocks and futures ",
            " pierre <unk> N years old will join the board as a nonexecutive director nov. N ",
            " mr. <unk> is chairman of <unk> n.v. the dutch publishing group "]
    for i in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        strs = i["text"].item().decode("utf8")
        assert strs == line[count]
        count += 1
    assert count == 9
    # Restore configuration
    ds.config.set_num_parallel_workers(original_num_parallel_workers)
    ds.config.set_seed(original_seed)


def test_penn_treebank_dataset_shuffle_global1():
    original_num_parallel_workers = config_get_set_num_parallel_workers(1)
    original_seed = config_get_set_seed(246)
    data = ds.PennTreebankDataset(FILE_DIR, usage='all', shuffle=ds.Shuffle.GLOBAL)
    count = 0
    line = [" two weeks ago viewers of several nbc <unk> consumer segments started calling a N number for advice on various <unk> issues ",
            " aer banknote berlitz calloway centrust cluett fromstein gitano guterman hydro-quebec ipo kia memotec mlx nahb punts rake regatta rubens sim snack-food ssangyong swapo wachter ",
            " but while the new york stock exchange did n't fall apart friday as the dow jones industrial average plunged N points most of it in the final hour it barely managed to stay this side of chaos ",
            " pierre <unk> N years old will join the board as a nonexecutive director nov. N ",
            " mr. <unk> is chairman of <unk> n.v. the dutch publishing group ",
            " some circuit breakers installed after the october N crash failed their first test traders say unable to cool the selling panic in both stocks and futures ",
            " <unk> <unk> watching abc 's monday night football can now vote during <unk> for the greatest play in N years from among four or five <unk> <unk> ",
            " no it was n't black monday ",
            " consumers may want to move their telephones a little closer to the tv set "]
    for i in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        strs = i["text"].item().decode("utf8")
        assert strs == line[count]
        count += 1
    assert count == 9
    # Restore configuration
    ds.config.set_num_parallel_workers(original_num_parallel_workers)
    ds.config.set_seed(original_seed)


def test_penn_treebank_dataset_num_samples():
    data = ds.PennTreebankDataset(FILE_DIR, usage='all', num_samples=2)
    count = 0
    for _ in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        count += 1
    assert count == 2


def test_penn_treebank_dataset_distribution():
    data = ds.PennTreebankDataset(FILE_DIR, usage='all', num_shards=2, shard_id=1)
    count = 0
    for _ in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        count += 1
    assert count == 5


def test_penn_treebank_dataset_repeat():
    data = ds.PennTreebankDataset(FILE_DIR, usage='test', shuffle=False)
    data = data.repeat(3)
    count = 0
    line = [" no it was n't black monday ",
            " but while the new york stock exchange did n't fall apart friday as the dow jones industrial average plunged N points most of it in the final hour it barely managed to stay this side of chaos ",
            " some circuit breakers installed after the october N crash failed their first test traders say unable to cool the selling panic in both stocks and futures ",
            " no it was n't black monday ",
            " but while the new york stock exchange did n't fall apart friday as the dow jones industrial average plunged N points most of it in the final hour it barely managed to stay this side of chaos ",
            " some circuit breakers installed after the october N crash failed their first test traders say unable to cool the selling panic in both stocks and futures ",
            " no it was n't black monday ",
            " but while the new york stock exchange did n't fall apart friday as the dow jones industrial average plunged N points most of it in the final hour it barely managed to stay this side of chaos ",
            " some circuit breakers installed after the october N crash failed their first test traders say unable to cool the selling panic in both stocks and futures "]
    for i in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        strs = i["text"].item().decode("utf8")
        assert strs == line[count]
        count += 1
    assert count == 9


def test_penn_treebank_dataset_get_datasetsize():
    data = ds.PennTreebankDataset(FILE_DIR, usage='test')
    size = data.get_dataset_size()
    assert size == 3

def test_penn_treebank_dataset_to_device():
    data = ds.PennTreebankDataset(FILE_DIR, usage='test')
    data = data.to_device()
    data.send()

def test_penn_treebank_dataset_exceptions():
    with pytest.raises(ValueError) as error_info:
        _ = ds.PennTreebankDataset(FILE_DIR, usage='test', num_samples=-1)
    assert "num_samples exceeds the boundary" in str(error_info.value)

    with pytest.raises(ValueError) as error_info:
        _ = ds.PennTreebankDataset("does/not/exist/no.txt")
    assert str(error_info.value)

    with pytest.raises(ValueError) as error_info:
        _ = ds.PennTreebankDataset("")
    assert  str(error_info.value)

    def exception_func(item):
        raise Exception("Error occur!")
    with pytest.raises(RuntimeError) as error_info:
        data = ds.PennTreebankDataset(FILE_DIR)
        data = data.map(operations=exception_func, input_columns=["text"], num_parallel_workers=1)
        for _ in data.__iter__():
            pass
    assert "map operation: [PyFunc] failed. The corresponding data files" in str(error_info.value)




if __name__ == "__main__":
    test_penn_treebank_dataset_one_file()
    test_penn_treebank_dataset_all_file()
    test_penn_treebank_dataset_num_samples_none()
    test_penn_treebank_dataset_shuffle_false4()
    test_penn_treebank_dataset_shuffle_false1()
    test_penn_treebank_dataset_shuffle_files4()
    test_penn_treebank_dataset_shuffle_files1()
    test_penn_treebank_dataset_shuffle_global4()
    test_penn_treebank_dataset_shuffle_global1()
    test_penn_treebank_dataset_num_samples()
    test_penn_treebank_dataset_distribution()
    test_penn_treebank_dataset_repeat()
    test_penn_treebank_dataset_get_datasetsize()
    test_penn_treebank_dataset_to_device()
    test_penn_treebank_dataset_exceptions()