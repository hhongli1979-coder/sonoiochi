import os
import shutil


def find_newest_ckpt_file(folder_path):
    ckpt_files = map(lambda f: os.path.join(folder_path, f),
                     filter(lambda f: f.endswith('.ckpt'),
                            os.listdir(folder_path)))
    return max(ckpt_files, key=os.path.getctime)


def find_ckpt_file(file_path):
    checkpoint_file_list = []
    if os.path.exists(file_path):
        ls = os.listdir(file_path)
        for line in ls:
            if line.endswith(".ckpt"):
                file_name = line.split(".ckpt")[0]
                checkpoint_file_list.append(file_name)
    return checkpoint_file_list


def clean_directory(case_name):
    cur_dir = os.getcwd()
    dir_name = os.path.join(cur_dir, case_name)
    if os.path.exists(dir_name):
        shutil.rmtree(dir_name)
