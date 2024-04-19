import time

from tests.st.networks.utils import EnvManager


def run_sdxl(path_dict, finetune_type=0, kbk=False, dvm=False, pynative=False, stats_memory=True,
             parallel=False, parallel_mode='DATA_PARALLEL', worker_num=1):
    """
    run sdxl
    Parameters:
        finetune_type: 0: vanilla, 1: lora, 2: dreambooth
    """
    # run train
    s = time.time()
    type_str = ['vallina', 'lora', 'dreambooth']
    print(f'Start running st, model: stable diffusion xl')
    print(f"type: {type_str[finetune_type]}")
    print(f"kbk: {kbk}")
    print(f"dvm: {dvm}")

    save_ckpt_interval = 100
    gradient_accumulation_steps = 4 if finetune_type == 1 else 1
    ms_enable_graph_kernel = 'True' if dvm else 'False'
    ms_mode = 1 if pynative else 0
    config_path = path_dict['train_config']

    args_list = [
        f"--config={config_path}",
        f"--ms_mode={ms_mode}",
        f'--weight=',
        f"--save_path={path_dict['work_dir']}",
        f"--save_ckpt_interval={save_ckpt_interval}",
        "--save_path_with_time=False",
        f"--max_device_memory=59GB",
        f"--ms_enable_graph_kernel={ms_enable_graph_kernel}",
        f"--gradient_accumulation_steps={gradient_accumulation_steps}"
    ]
    if finetune_type in [0, 1]:  # vanilla, lora
        args_list.extend([
            f"--data_path={path_dict['dataset_coyo']}",
        ])
    else:
        args_list.extend([
            f"--instance_data_path={path_dict['dataset_instance_sks_dog']}",
            f"--instance_prompt='A photo of a sks dog'",
            f"--class_data_path={path_dict['dataset_class_dog']}",
            f"--class_prompt='A photo of a dog'"
        ])

    if parallel:
        args_list.extend([
            f"--is_parallel=True",
            f"--parallel_mode={parallel_mode}",
            f"--optimizer_weight_shard_size={worker_num}"
        ])

    if finetune_type in [0, 1]:
        from train import train, get_parser_train
    else:
        from train_dreambooth import train, get_parser_train
        print("running dreambooth")

    with EnvManager(kbk=kbk, stats_memory=stats_memory):
        parser = get_parser_train()
        args, _ = parser.parse_known_args(args_list)
        print(f"args: {args}")
        train(args)

    t = time.time()
    cost = int((t-s)/60)
    print(f"St sdxl cost time: {cost}min")
