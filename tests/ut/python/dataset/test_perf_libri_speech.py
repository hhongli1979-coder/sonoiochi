import time, os
import numpy as np
import pytest
import torch
import mindspore.dataset as ds
from multiprocessing import cpu_count


data1_DIR=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../data/dataset/librispeech/data1/')
data2_DIR=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../data/dataset/librispeech/data2/')
data3_DIR=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../data/dataset/librispeech/data3/')
data4_DIR=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../data/dataset/librispeech/data4/')
data5_DIR=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../data/dataset/librispeech/data5/')



DATA_DIR = "/home/user06/zjm/data/genres/"


# def test_perf_imagefolder_perf_compare():
#     """ 性能对比验证用例 """
#     out_mindspore = test_perf_mindspore_001()
#     out_pytorch = test_perf_torchaudio_002()
#     assert (out_mindspore <= out_pytorch)

# @pytest.mark.level('level1')
# def test_perf_mindspore_001():
#     """ mindspore perf testcase:imagefolder op"""
#     total_time = 0
#     # 对ImageNet数据集的一个目录采样10000张图片进行数据集加载
#     dataset = ds.LibriSpeechDataset(DATA_DIR, usage='test-clean' , num_parallel_workers=8, shuffle=False)
#     # 设定开始时间戳
#     start_time = int(round(time.time() * 1000))
#     i = 0
#     for _ in dataset.create_dict_iterator(output_numpy=True):
#         i += 1
#     # 设定结束时间戳
#     end_time = int(round(time.time() * 1000))
#     total_time += end_time - start_time
#     print(i)

#     # 计算diff和
#     print("***MINDSPORE***The LibriSpeechDataset num_samples:10000 total_time diff1 is  {} ******".format(
#         end_time - start_time))
#     return total_time

# def test_perf_imagefolder_torch_002():
#     """ torch perf testcase:imagefolder op"""
#     total_time = 0
#     # 对ImageNet数据集的一个目录采样10000张图片进行数据集加载
#     dataset = datasets.ImageFolder(dataset_dir, transforms.Compose([
#         transforms.ToTensor()
#     ]))
#     indices = torch.randperm(len(dataset)).tolist()
#     dataset = Subset(dataset, indices[0:10000])
#     # 设定开始时间戳
#     start_time = int(round(time.time() * 1000))
#     train_loader = torch.utils.data.DataLoader(
#         dataset,
#         batch_size=1, shuffle=False,
#         num_workers=8, pin_memory=True)
#     i = 0
#     for _ in iter(train_loader):
#         i += 1
#     # 设定结束时间戳
#     end_time = int(round(time.time() * 1000))
#     total_time += end_time - start_time
#     print(i)
#     # 计算diff和
#     print("***PYTORCH***The LibriSpeechDataset num_samples:10000 total_time diff1 is  {} ******".format(
#         end_time - start_time))
#     return total_time



#1正常pipeline
@pytest.mark.level('level1')
def test_func_gtzan_dataset_11():
    dataset = ds.LibriSpeechDataset(data1_DIR)
    num = 0 
    for data in dataset.create_dict_iterator(output_numpy=True,num_epochs=1):
        assert "waveform" in str(data.keys())
        print(data["waveform"])
        assert "sample_rate" in str(data.keys())
        print(data["sample_rate"])
        assert "utterance" in str(data.keys())
        print(data["utterance"])
        assert "utterance_id" in str(data.keys())
        print(data["speaker_id"])
        assert "utterance_id" in str(data.keys())
        print(data["chapter_id"])
        assert "utterance_id" in str(data.keys())
        print(data["utterance_id"])
        num += 1
    assert num == 8

#2异常pipeline

@pytest.mark.level('level2')
def test_func_gtzan_dataset_12_1():

    with pytest.raises(RuntimeError, match="Unexpected error. Labels are not equal to the number of files."):
        dataset = ds.LibriSpeechDataset(data3_DIR)
        num_iter = 0
        for data in dataset.create_dict_iterator(output_numpy=True):
            assert "waveform" in str(data.keys())
            num_iter += 1

@pytest.mark.level('level2')
def test_func_gtzan_dataset_12_2():

    with pytest.raises(RuntimeError, match="Unexpected error. Failed to read audio information, error submitting the packet to the decoder!"):
        dataset = ds.LibriSpeechDataset(data4_DIR)
        num_iter = 0
        for data in dataset.create_dict_iterator(output_numpy=True):
            assert "waveform" in str(data.keys())
            num_iter += 1



@pytest.mark.level('level2')
def test_func_gtzan_dataset_12_3():

    with pytest.raises(RuntimeError, match="Unexpected error. Labels are not equal to the number of files."):
        dataset = ds.LibriSpeechDataset(data5_DIR)
        num_iter = 0
        for data in dataset.create_dict_iterator(output_numpy=True):
            assert "waveform" in str(data.keys())
            num_iter += 1


#参数完备性测试

#13无输入路径
@pytest.mark.level('level2')
def test_func_gtzan_dataset_13():
    with pytest.raises(TypeError, match="missing a required argument: 'dataset_dir'"):
        dataset = ds.LibriSpeechDataset()
        num_iter = 0
        for data in dataset.create_dict_iterator(output_numpy=True):
            num_iter += 1

#14多参数
@pytest.mark.level('level2')
def test_func_gtzan_dataset_14():
    num_samples = 6
    num_parallel_workers = 8
    shuffle = True
    usage="test-clean"
    num_shards = 3
    shard_id = 2
    more_para = None

    with pytest.raises(TypeError, match="got an unexpected keyword argument 'more_para'"):
        dataset = ds.LibriSpeechDataset(data1_DIR, num_samples=num_samples, usage=usage,num_parallel_workers=num_parallel_workers,
                                        shuffle=shuffle, num_shards=num_shards, shard_id=shard_id, more_para=more_para)
        num_iter = 0
        for data in dataset.create_dict_iterator(output_numpy=True):
            num_iter += 1
            assert "waveform" in str(data.keys())

#参数异常验证



@pytest.mark.level('level2')
def test_func_gtzan_dataset_15():
    """dataset_file is null"""

    dataset_dir = ""
    with pytest.raises(ValueError, match="The folder {} does not exist or is not a directory or permission denied!".format(dataset_dir)):
        dataset = ds.LibriSpeechDataset(dataset_dir)
        num_iter = 0
        for data in dataset.create_dict_iterator(output_numpy=True):
            num_iter += 1
            assert "waveform" in str(data.keys())


@pytest.mark.level('level2')
def test_func_gtzan_dataset_16():
    """dataset_file is !@#$%^&*"""

    dataset_dir = "!!!!!!"
    with pytest.raises(ValueError, match="The folder {} does not exist or is not a directory or permission denied!".format(dataset_dir)):
        dataset = ds.LibriSpeechDataset(dataset_dir)
        num_iter = 0
        for data in dataset.create_dict_iterator(output_numpy=True):
            num_iter += 1
            assert "waveform" in str(data.keys())

@pytest.mark.level('level2')
def test_func_gtzan_dataset_17():
    """dataset_file is list """
    dataset_dir=[data1_DIR,data2_DIR]
    with pytest.raises(TypeError, match=r"is not of type \[<class 'str'>\], but got <class 'list'>"):
        dataset = ds.LibriSpeechDataset(dataset_dir)
        for num_ita in dataset.create_dict_iterator(output_numpy=True,num_epochs=1):
            num_ier = 0
            datter += 1
            assert "waveform" in str(data.keys())

@pytest.mark.level('level2')
def test_func_gtzan_dataset_18():
    """dataset_file is 1"""

    dataset_dir = 1
    with pytest.raises(TypeError, match=r"is not of type \[<class 'str'>\], but got <class 'int'>"):
        dataset = ds.LibriSpeechDataset(dataset_dir)
        num_iter = 0
        for data in dataset.create_dict_iterator(output_numpy=True):
            num_iter += 1
            assert "waveform" in str(data.keys())

@pytest.mark.level('level2')
def test_func_gtzan_dataset_19():
    
    dataset_dir = os.path.join(data1_DIR, "notexsist")
    with pytest.raises(ValueError, match=r" * does not exist or is not a directory or permission denied!"):
        dataset = ds.LibriSpeechDataset(dataset_dir)
        num_iter = 0
        for data in dataset.create_dict_iterator(output_numpy=True):
            num_iter += 1
            assert "waveform" in str(data.keys())

#20无有效数据
@pytest.mark.level('level2')
def test_func_gtzan_dataset_20():

    with pytest.raises(RuntimeError, match="Unexpected error. Invalid data, no valid data matching the dataset API."):
        dataset = ds.LibriSpeechDataset(data2_DIR)
        num_iter = 0
        for data in dataset.create_dict_iterator(output_numpy=True):
            assert "waveform" in str(data.keys())
            num_iter += 1




#21存在格式错误文件
@pytest.mark.level('level2')
def test_func_gtzan_dataset_21():

    with pytest.raises(RuntimeError, match="Unexpected error. Failed to read audio information, error submitting the packet to the decoder!"):
        dataset = ds.LibriSpeechDataset(data4_DIR)
        num_iter = 0
        for data in dataset.create_dict_iterator(output_numpy=True):
            assert "waveform" in str(data.keys())
            num_iter += 1

#22路径是文件
@pytest.mark.level('level2')
def test_func_gtzan_dataset_22():

    dir=os.path.join(data1_DIR,'121/121726/121-121726-0000.flac')
    with pytest.raises(ValueError, match="The folder {} does not exist or is not a directory or permission denied!".format(dir)):
        dataset = ds.LibriSpeechDataset(dir)
        num_iter = 0
        for data in dataset.create_dict_iterator(output_numpy=True):
            assert "waveform" in str(data.keys())
            num_iter += 1


#8usage为空
@pytest.mark.level('level2')
def test_func_gtzan_dataset_23():
    with pytest.raises(ValueError, match=r"Input usage is not within the valid set of *"):
        dataset = ds.LibriSpeechDataset(data1_DIR, usage="")
        num_iter = 0
        for data in dataset.create_dict_iterator(output_numpy=True,num_epochs=1):
            assert "waveform" in str(data.keys())
            num_iter += 1

#9不存在的usage
@pytest.mark.level('level2')
def test_func_gtzan_dataset_24():
    with pytest.raises(ValueError, match=r"Input usage is not within the valid set of *"):
        dataset = ds.LibriSpeechDataset(data1_DIR, usage="123")
        num_iter = 0
        for data in dataset.create_dict_iterator(output_numpy=True,num_epochs=1):
            num_iter += 1
            assert "waveform" in str(data.keys())

@pytest.mark.level('level2')
def test_func_gtzan_dataset_25():
    with pytest.raises(ValueError, match=r"Input usage is not within the valid set of *"):
        dataset = ds.LibriSpeechDataset(data1_DIR, usage="!!!!!!")
        num_iter = 0
        for data in dataset.create_dict_iterator(output_numpy=True,num_epochs=1):
            num_iter += 1
            assert "waveform" in str(data.keys())

@pytest.mark.level('level2')
def test_func_gtzan_dataset_26():
    with pytest.raises(TypeError, match="Argument usage"):
        dataset = ds.LibriSpeechDataset(data1_DIR, usage=1)
        num_iter = 0
        for data in dataset.create_dict_iterator(output_numpy=True,num_epochs=1):
            num_iter += 1
            assert "waveform" in str(data.keys())

#10usage为列表
@pytest.mark.level('level2')
def test_func_gtzan_dataset_27():
    with pytest.raises(TypeError, match=r"is not of type \[<class 'str'>\], but got <class 'list'>"):
        dataset = ds.LibriSpeechDataset(data1_DIR, usage=['traning','test-clean'])
        for num_ita in dataset.create_dict_iterator(output_numpy=True,num_epochs=1):
            num_ier = 0
            datter += 1
            assert "waveform" in str(data.keys())


#参数正常


''' 
    3.1.2 参数正常验证
'''


@pytest.mark.level('level1')
def test_func_gtzan_dataset_28():
    """num_parallel_workers < cpu_count() """

    num_parallel_workers = 6
    dataset = ds.LibriSpeechDataset(data1_DIR, num_parallel_workers=num_parallel_workers)
    i = 0
    for data in dataset.create_dict_iterator(output_numpy=True):
        i += 1
        assert "waveform" in str(data.keys())
    assert i == 8




@pytest.mark.level('level1')
def test_func_gtzan_dataset_29():
    """num_samples is 3010"""

    num_samples = 30
    dataset = ds.LibriSpeechDataset(data1_DIR, num_samples=num_samples)
    num_iter = 0
    for data in dataset.create_dict_iterator(output_numpy=True):
        num_iter += 1
        assert "waveform" in str(data.keys())
    assert num_iter == 8


@pytest.mark.level('level1')
def test_func_gtzan_dataset_30():
    """num_parallel_workers = cpu_count() """

    num_parallel_workers = cpu_count()
    dataset = ds.LibriSpeechDataset(data1_DIR, num_parallel_workers=num_parallel_workers)
    i = 0
    for data in dataset.create_dict_iterator(output_numpy=True):
        i += 1
        assert "waveform" in str(data.keys())
    assert i == 8


@pytest.mark.level('level1')
def test_func_gtzan_dataset_31():
    """num_parallel_workers value is 4"""

    num_parallel_workers = 4
    dataset = ds.LibriSpeechDataset(data1_DIR, num_parallel_workers=num_parallel_workers)
    i = 0
    for data in dataset.create_dict_iterator(output_numpy=True):
        i += 1
        assert "waveform" in str(data.keys())
    assert i == 8


@pytest.mark.level('level1')
def test_func_gtzan_dataset_32():
    """num_shards is 4 shard_id is 0"""

    num_shards = 4
    shard_id = 0
    dataset = ds.LibriSpeechDataset(data1_DIR, num_shards=num_shards, shard_id=shard_id)
    num_iter = 0
    for data in dataset.create_dict_iterator(output_numpy=True):
        assert "waveform" in str(data.keys())
        num_iter += 1
    assert num_iter == 2


@pytest.mark.level('level1')
def test_func_gtzan_dataset_33():
    """num_shards is 1 """

    num_shards = 1
    shard_id = 0
    dataset = ds.LibriSpeechDataset(data1_DIR, num_shards=num_shards, shard_id=shard_id)
    num_iter = 0
    for data in dataset.create_dict_iterator(output_numpy=True):
        assert "waveform" in str(data.keys())
        num_iter += 1
    assert num_iter == 8


@pytest.mark.level('level1')
def test_func_gtzan_dataset_34():
    """num_shards is 15 """

    num_shards = 15
    shard_id = 6
    dataset = ds.LibriSpeechDataset(data1_DIR, num_shards=num_shards, shard_id=shard_id)
    num_iter = 0
    for data in dataset.create_dict_iterator(output_numpy=True):
        assert "waveform" in str(data.keys())
        num_iter += 1
    assert num_iter == 1


@pytest.mark.level('level1')
def test_func_gtzan_dataset_35():
    """sampler is RandomSampler"""

    # define parameters
    replacement = True
    num_samples = 5

    # apply dataset operations
    sampler = ds.RandomSampler(replacement=replacement, num_samples=num_samples)
    dataset = ds.LibriSpeechDataset(data1_DIR, sampler=sampler)
    num_iter = 0
    for _ in dataset.create_dict_iterator(output_numpy=True):
        num_iter += 1
    assert num_iter == 5


'''
    3.1.3 功能用例-数据集加载算子 : basic_ops 
    所有数据集basic_ops验证算子 （batch / shuffle / map）
'''


@pytest.mark.level('level0')
def test_acc_shuffle_001():
    """ test shuffle normal"""

    buffer_size = 6
    dataset = ds.LibriSpeechDataset(data1_DIR)
    ds.config.set_seed(58)
    dataset = dataset.shuffle(buffer_size)
    i = 0
    for _ in dataset.create_dict_iterator(output_numpy=True):
        i += 1
    assert i == 8


@pytest.mark.level('level1')
def test_func_map_001():
    """ test operations is function """

    input_columns = ["waveform"]
    audio1, audio2 = [], []
    dataset = ds.LibriSpeechDataset(data1_DIR)
    for data in dataset.create_dict_iterator(output_numpy=True):
        audio1.extend(data['waveform'])
    operations = [(lambda x: x + x)]
    dataset = dataset.map(input_columns=input_columns, operations=operations)
    for data in dataset.create_dict_iterator(output_numpy=True):
        audio2.extend(data['waveform'])
    assert audio1 != audio2


''' 
    3.1.3 功能用例-数据集加载算子 : basic_ops 
    mappable数据集basic_ops验证（use_sampler/split）
'''


@pytest.mark.level('level0')
def test_acc_use_sampler_001():
    """ test use_sampler normal """

    dataset = ds.LibriSpeechDataset(data1_DIR, shuffle=False)
    dataset1, _ = dataset.split([0.8, 0.2], False)
    distributed_sampler = ds.DistributedSampler(2, 0)
    dataset1.use_sampler(distributed_sampler)
    i = 0
    for _ in dataset1.create_dict_iterator(output_numpy=True):
        i += 1
    assert i == 3


@pytest.mark.level('level0')
def test_acc_split_001():
    """ test split normal,list of int """

    audionet_map = {(1089, 134686) : 0, (1089, 134691) : 1 ,(121, 121726) : 2, (121, 123852) : 3, }
    dataset = ds.LibriSpeechDataset(data1_DIR, shuffle=False)
    dataset = dataset.take(8)
    dataset1, dataset2 = dataset.split([4, 4], randomize=False)
    s1_output = []
    for item in dataset1.create_dict_iterator(output_numpy=True):
        s1_output.append(audionet_map[(item["speaker_id"].item(),item["chapter_id"].item())])
    s2_output = []
    for item in dataset2.create_dict_iterator(output_numpy=True):
        s2_output.append(audionet_map[(item["speaker_id"].item(),item["chapter_id"].item())])

    assert s1_output == [0, 0, 1, 1]
    assert s2_output == [2, 2, 3, 3]