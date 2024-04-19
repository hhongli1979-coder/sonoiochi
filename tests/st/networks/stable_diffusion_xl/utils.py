import os
import shutil
import sys


def init_path():
    workspace_path = os.path.dirname(os.path.abspath(__file__))
    workspace_path = os.path.abspath(os.path.join(workspace_path, "../"))  # dir under networks
    if os.path.exists(os.path.join(workspace_path, "mindone/examples/stable_diffusion_xl/tests")):
        new_name = os.path.join(workspace_path, "mindone/examples/stable_diffusion_xl/sdxl_tests")
        if os.path.exists(new_name):
            shutil.rmtree(new_name)
        os.rename(os.path.join(workspace_path, "mindone/examples/stable_diffusion_xl/tests"),
                  new_name)

    # add stable_diffusion_xl model path to PYTHONPATH
    project_path = os.path.join(workspace_path, "mindone/examples/stable_diffusion_xl/")
    sys.path.insert(0, project_path)

    # pretrained weight path
    resource_dataset_dir = "/home/workspace/mindspore_dataset/mindone"
    resource_ckpt_dir = "/home/workspace/mindspore_ckpt/mindone"
    weight_path = os.path.join(resource_ckpt_dir, "sd_xl_base_1.0_ms.ckpt")
    dataset_coyo_path = os.path.join(resource_dataset_dir, "coyo_mini_1")
    dataset_instance_sks_dog_path = os.path.join(resource_dataset_dir, "dog")
    dataset_class_dog_path = os.path.join(resource_dataset_dir, "class_data_dog")

    work_root = os.path.join(project_path, 'st_work_dir')

    return dict(workspace=workspace_path,
                project=project_path,
                weight=weight_path,
                work_root=work_root,
                dataset_coyo=dataset_coyo_path,
                dataset_instance_sks_dog=dataset_instance_sks_dog_path,
                dataset_class_dog=dataset_class_dog_path,
                )


def write_one_result(dst_path, content, print_stdout=True, end='\n'):
    if print_stdout:
        print(content)

    with open(dst_path, mode='a') as f:
        f.write(content + end)
