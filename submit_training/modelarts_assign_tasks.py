#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ModelArts 专属资源池训练作业提交脚本
支持从JSON配置文件加载默认配置，命令行参数可覆盖配置
"""

import argparse
from doctest import debug_script
import json
import os
import re
from datetime import datetime
from pathlib import Path
from re import A
from typing import Any, Dict, List
from modelarts.session import Session
from modelarts.train_params import TrainingFiles, OutputData, InputData
from modelarts.estimatorV2 import Estimator

_DESCRIPTION_MAX_LEN = 256
_DESCRIPTION_ALLOWED_RE = re.compile(
    r'[^\u4e00-\u9fffA-Za-z0-9_\-\s,.]'
)


def sanitize_job_description(description: str, max_len: int = _DESCRIPTION_MAX_LEN) -> str:
    """ModelArts: allowed chars and max 256."""
    if not description:
        return description
    cleaned = _DESCRIPTION_ALLOWED_RE.sub(' ', description)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip()
    return cleaned


def _expand_env_in_obj(value):
    """递归展开对象中的环境变量占位符，例如 ${VAR}."""
    if isinstance(value, dict):
        return {k: _expand_env_in_obj(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env_in_obj(v) for v in value]
    if isinstance(value, str):
        # 使用系统环境变量展开 ${VAR} / $VAR
        return os.path.expandvars(value)
    return value


def load_config(config_file="modelarts_config.json"):
    """加载JSON配置文件，并展开环境变量占位符。"""
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"配置文件 {config_file} 不存在")

    with open(config_file, 'r', encoding='utf-8') as f:
        raw = json.load(f)

    # 展开环境变量
    config = _expand_env_in_obj(raw)

    # 兼容 session 中的 user_name 与 username 键名
    session_cfg = config.get('session', {})
    if 'user_name' in session_cfg and 'username' not in session_cfg:
        session_cfg['username'] = session_cfg['user_name']
    config['session'] = session_cfg

    return config


# Fixme: use default config
def extract_hyperparams_from_config_name(config_file):
    """从配置文件名中提取超参数信息

    Args:
        config_file: 配置文件路径，如 'configs/modelarts_config_lr1e-4.json'

    Returns:
        str: 提取的超参数信息，如 'lr1e-4'
    """
    # 获取文件名（不包含路径）
    filename = os.path.basename(config_file)

    # 使用正则表达式匹配 config_ 和 . 之间的内容
    pattern = r'config_(.+?)\.'
    match = re.search(pattern, filename)

    if match:
        return match.group(1)
    else:
        # 如果没有匹配到，返回默认值
        return ""


def convert_hyperparameters_to_parameters(config):
    """
    将JSON配置文件中的hyperparameters转换为ModelArts SDK的parameters格式

    根据华为云文档: https://support.huaweicloud.com/sdkreference-modelarts/modelarts_04_0422.html
    parameters格式为: [{"name": "param_name", "value": "param_value"}]

    Args:
        config: 配置字典，包含hyperparameters项

    Returns:
        List[Dict[str, Any]]: 符合ModelArts SDK格式的parameters列表
    """
    hyperparameters = config.get('hyperparameters', {})

    # 转换为ModelArts SDK的parameters格式
    parameters = []
    for key, value in hyperparameters.items():
        parameters.append({
            "name": key,
            "value": value
        })

    return parameters


def create_session(config, AK_SK_success=True):
    """创建Session，支持多种鉴权方式的自动切换"""
    session_config = config.get('session', {})

    # 方式1: AK-SK鉴权
    if session_config.get('access_key') and session_config.get('secret_key') and AK_SK_success:
        session = Session(
            access_key=session_config.get('access_key'),
            secret_key=session_config.get('secret_key'),
            project_id=session_config.get('project_id'),
            region_name=session_config.get('region_name')
        )

    # 方式2: 用户名密码鉴权
    else:
        # IAM用户认证
        session = Session(
            account=session_config.get('account'),
            username=session_config.get('username'),
            password=session_config.get('password'),
            project_id=session_config.get('project_id'),
            region_name=session_config.get('region_name')
                    )
    return session

def test_session_login(session):
    """测试Session登录状态"""
    try:
        print("检查Session登录状态...")
        # 尝试获取项目信息来验证登录状态
        project_id = session.project_id
        region_name = session.region_name
        print(f"项目ID: {project_id}")
        print(f"区域: {region_name}")

        # 尝试获取训练作业列表来验证权限
        try:
            job_list = Estimator.get_job_list(session, limit=1)
            print("✓ Session登录成功，可以访问ModelArts服务")
            return True
        except Exception as e:
            print(f"✗ 无法访问ModelArts服务: {e}")
            return False
    except Exception as e:
        print(f"✗ Session登录检查失败: {e}")
        return False


def test_session_permissions(session, pool_id):
    """测试Session权限，检查是否有权限使用指定的专属资源池"""
    try:
        print(f"检查专属资源池权限: {pool_id}")
        # 尝试获取专属资源池列表来验证权限
        pool_list = Estimator.get_job_pool_list(session)
        available_pools = [pool['pool_id'] for pool in pool_list.get('pools', [])]

        print(f"专属资源池列表响应: {pool_list}")

        if pool_id in available_pools:
            print(f"✓ 有权限使用专属资源池: {pool_id}")
            return True
        else:
            print(f"✗ 无权限使用专属资源池: {pool_id}")
            print(f"可用的专属资源池: {available_pools}")
            return False
    except Exception as e:
        print(f"✗ 权限检查失败: {e}")
        return False


def submit_training_job(config, config_file=None, job_name=None, use_custom_image=True, debug=False, description_prefix=None, **kwargs):
    """提交训练作业到专属资源池"""

    session = create_session(config)
    pool_id = kwargs.get('pool_id') or config['training_config']['pool_id']
    code_dir = kwargs.get('code_dir') or config['training_files']['code_dir']
    boot_file = kwargs.get('boot_file') or config['training_files']['boot_file']
    input_path = kwargs.get('input_path')
    if not input_path and 'inputs' in config and config['inputs']:
        input_path = config['inputs'][0]['obs_path']

    # test_session_permissions(session, pool_id)

    # 训练文件配置
    training_files = TrainingFiles(code_dir=code_dir, boot_file=boot_file)

    # 输入配置（如果有输入数据）
    inputs = []
    if input_path:
        inputs = [InputData(obs_path=input_path, name="data_url")]

    # 创建Estimator - 自定义镜像训练作业
    if use_custom_image:
        # 自定义镜像训练作业
        custom_image_config = config.get('custom_image', {})
        user_image_url = kwargs.get('user_image_url') or custom_image_config.get('user_image_url')
        # 优先使用命令行传入的 user_command，否则使用配置文件中的
        user_command = kwargs.get('user_command') or custom_image_config.get('user_command')

        if not user_image_url or not user_command:
            raise ValueError("使用自定义镜像时必须指定 user_image_url 和 user_command")

        # 从hyperparameters生成parameters（仅用于ModelArts记录，不追加到命令）
        parameters = convert_hyperparameters_to_parameters(config)
        print(f"使用hyperparameters生成的parameters: {parameters}")
        print(f"启动命令: {user_command}")

        print(f"自定义镜像: {user_image_url}")
        print(f"启动命令: {user_command}")

        # 设置环境变量，确保 MA_JOB_DIR 被正确传递
        env_variables = config.get('environment_variables', {})
        # 如果配置中没有 MA_JOB_DIR，使用 working_dir 作为默认值
        if 'MA_JOB_DIR' not in env_variables:
            env_variables['MA_JOB_DIR'] = config['training_config']['working_dir']

        print(f"环境变量: {env_variables}")

        # 构建 job_description
        if debug:
            job_description = "test"
        else:
            job_description = ""

        # 从配置文件路径中解析 stage 和 dataset
        # 期望路径格式: configs/{stage}/{dataset}/modelarts_config_*.json
        # 或通用格式: configs/modelarts_config.json（此时从user_command中提取）
        config_path = config_file if config_file else ''
        stage = None
        dataset = None

        if config_path:
            path_parts = Path(config_path).parts
            try:
                configs_idx = path_parts.index('internvl3_5_configs')
                if configs_idx + 2 < len(path_parts):
                    stage = path_parts[configs_idx + 1]
                    dataset = path_parts[configs_idx + 2]
            except (ValueError, IndexError):
                pass

        # 如果路径解析失败，尝试从 user_command 中提取参数
        model_size = None
        if user_command:
            import re

            # 提取模型大小（从脚本路径中）
            # 例如：shell/internvl3.5/2b/internvl3.5_2b.sh -> 2b
            model_size_match = re.search(r'shell/internvl\d+\.?\d*/([\w]+b[\w]*)/', user_command)
            if model_size_match:
                model_size = model_size_match.group(1)

            if not stage:
                stage_match = re.search(r'--stage\s+(\S+)', user_command)
                if stage_match:
                    stage = stage_match.group(1)
                elif re.search(r'train_dist\.sh', user_command):
                    stage = "train_dist"
                elif re.search(r'eval_model_suite\.sh', user_command):
                    stage = "eval_suite"
                elif re.search(r'eval_vllm_probe\.sh', user_command):
                    stage = "eval_vllm_probe"
                elif re.search(r'test_ma_submit_from_container\.py', user_command):
                    stage = "incontainer_submit_test"
                else:
                    raise ValueError(f"从 user_command 中提取 --stage 参数失败，配置文件路径格式不符合预期: {config_path}")

            if not dataset:
                data_file_match = re.search(r'--data_file\s+(\S+)', user_command)
                datasets_match = re.search(r'DATASETS=([^\s]+)', user_command)
                if data_file_match:
                    dataset = data_file_match.group(1)  # 使用完整的 data_file
                elif datasets_match:
                    dataset = datasets_match.group(1)
                else:
                    dataset = "default"

        # 获取实验者：优先从 user_command 提取，否则使用配置文件
        experimenter = config.get('hyperparameters', {}).get(
            'experimenter',
            config['training_config'].get('experimenter', 'lyh'),
        )
        if user_command:
            experimenter_match = re.search(r'--experimenter[=\s]+["\']?(\S+?)["\']?(?:\s|$)', user_command)
            if experimenter_match:
                experimenter = experimenter_match.group(1)

        # 提取 deepspeed 配置的 zero stage 信息
        zero_stage_suffix = None
        if user_command:
            deepspeed_match = re.search(r'--deepspeed\s+["\']?(\S+?)["\']?(?:\s|$)', user_command)
            if deepspeed_match:
                deepspeed_config = deepspeed_match.group(1)
                # 从配置文件名中提取 zero_stage 数字，如 zero_stage2_config_npu_sam.json -> z2
                stage_match = re.search(r'zero_stage(\d+)', deepspeed_config)
                if stage_match:
                    zero_stage_suffix = f"z{stage_match.group(1)}"

        # 生成 job_name（ModelArts: 1-64 chars, [A-Za-z0-9_-]）
        # AFBM 规范名 Eval/Train_Model-...-{MMDD}_{HHMM} 不再追加后缀
        if job_name and re.match(r'^(Eval|Train)_Model-', job_name) and re.search(r'-[0-9]{4}_[0-9]{4}$', job_name):
            ts_suffix = ""
        else:
            ts_suffix = f"_{datetime.now().strftime('%m%d%H%M%S')}"

        def _fit_job_name(base: str) -> str:
            max_base = 64 - len(ts_suffix)
            if len(base) > max_base:
                base = base[:max_base].rstrip('-_')
            return f"{base}{ts_suffix}" if ts_suffix else base

        if not job_name:
            # 默认格式: IVL3.5-{model_size}-{stage}-{data_file}-{zero_stage}-{experimenter}_{timestamp}
            job_name_parts = ["IVL3.5"]
            if model_size:
                job_name_parts.append(model_size)
            if stage:
                job_name_parts.append(stage)
            if dataset:
                job_name_parts.append(dataset)
            if zero_stage_suffix:
                job_name_parts.append(zero_stage_suffix)
            job_name_parts.append(experimenter)
            job_name = _fit_job_name('-'.join(job_name_parts))
        else:
            # 自定义 job_name，追加 zero_stage 后缀与时间戳
            if zero_stage_suffix:
                job_name = f"{job_name}-{zero_stage_suffix}"
            job_name = _fit_job_name(job_name)

        print(f"=== 训练作业配置 ===")
        print(f"作业名称: {job_name}")
        print(f"专属资源池: {pool_id}")
        print(f"代码目录: {code_dir}")
        print(f"启动文件: {boot_file}")
        print(f"输入数据: {input_path or '未指定'}")
        print(f"使用自定义镜像: {use_custom_image}")
        print("====================")

        # 从 user_command 中提取关键训练参数
        extra_info = []
        if user_command:
            # 检查是否调用了 run_multi_hyperparams 脚本（批量实验模式）
            multi_hyperparams_match = re.search(r'bash\s+(shell/run_multi_hyperparams_\w+\.sh)', user_command)

            if multi_hyperparams_match:
                # 读取脚本文件提取超参数配置
                script_path = multi_hyperparams_match.group(1)
                # 构建完整路径
                full_script_path = os.path.join(
                    config['training_config'].get('local_code_dir', ''),
                    script_path
                )

                if os.path.exists(full_script_path):
                    with open(full_script_path, 'r', encoding='utf-8') as f:
                        script_content = f.read()

                    # 提取超参数数组
                    lr_match = re.search(r'LEARNING_RATES=\(([\d\s.e-]+)\)', script_content)
                    gas_match = re.search(r'GRADIENT_ACCUMULATION_STEPS=\(([\d\s]+)\)', script_content)
                    wr_match = re.search(r'WARMUP_RATIOS=\(([\d\s.]+)\)', script_content)

                    if lr_match:
                        lrs = lr_match.group(1).strip().split()
                        if len(lrs) == 1:
                            extra_info.append(f"lr_{lrs[0]}")
                        else:
                            extra_info.append(f"lr_{lrs[0]}-{lrs[-1]}")

                    if gas_match:
                        gas_values = gas_match.group(1).strip().split()
                        if len(gas_values) == 1:
                            extra_info.append(f"gas_{gas_values[0]}")
                        else:
                            extra_info.append(f"gas_{gas_values[0]}-{gas_values[-1]}")

                    if wr_match:
                        wrs = wr_match.group(1).strip().split()
                        if len(wrs) == 1:
                            extra_info.append(f"wr_{wrs[0]}")
                        else:
                            extra_info.append(f"wr_{wrs[0]}-{wrs[-1]}")
            else:
                # 单次实验模式：直接从命令中提取参数
                # 定义需要提取的关键参数（按重要性排序）
                key_params = [
                    'learning_rate', 'gradient_accumulation_steps', 'per_device_train_batch_size',
                    'warmup_ratio', 'weight_decay', 'num_train_epochs',
                    'use_sam', 'sam_rho', 'sam_adaptive',
                    'max_seq_length', 'deepspeed'
                ]

                # 提取所有 --param value 格式的参数
                param_pattern = r'--([a-z_]+)[\s=]+(\S+)'
                matches = re.findall(param_pattern, user_command)

                # 先收集所有匹配的参数到字典
                params_dict = {}
                for param_name, param_value in matches:
                    if param_name in key_params:
                        params_dict[param_name] = param_value

                # 按照 key_params 的顺序输出
                for param_name in key_params:
                    if param_name in params_dict:
                        param_value = params_dict[param_name]

                        # 将参数名转换为首字母缩写
                        abbr = ''.join([word[0] for word in param_name.split('_')])

                        # 处理特殊值：简化文件名
                        if param_name == 'deepspeed':
                            if 'zero_stage' in param_value:
                                stage_match = re.search(r'zero_stage(\d+)', param_value)
                                if stage_match:
                                    param_value = f"z{stage_match.group(1)}"

                        extra_info.append(f"{abbr}_{param_value}")

        description_parts = []
        if job_description:
            description_parts.append(job_description)
        if description_prefix:
            description_parts.append(description_prefix)
        description_parts.append(experimenter)

        # 添加模型大小
        if model_size:
            description_parts.append(model_size)

        description_parts.extend([stage, dataset])

        # 将超参数信息用 _ 连接成一个字符串
        if extra_info:
            hyperparams_str = "_".join(extra_info)
            description_parts.append(hyperparams_str)

        description = " ".join(description_parts)

        # 从配置文件名中提取超参数信息
        if config_file:
            hyperparams = extract_hyperparams_from_config_name(config_file)
            if hyperparams:
                description += f" {hyperparams}"

        description = sanitize_job_description(description)
        print(f"作业描述 ({len(description)} chars): {description}")

        estimator = Estimator(
            session=session,
            training_files=training_files,
            parameters=parameters,
            user_image_url=user_image_url,
            user_command=user_command,
            train_instance_type=config['training_config']['train_instance_type'],
            train_instance_count=config['training_config']['train_instance_count'],
            pool_id=pool_id,
            log_url=config['training_config']['log_url'],
            env_variables=env_variables,
            workspace_id=config['workspace_id'],
            working_dir=config['training_config']['working_dir'],
            local_code_dir=config['training_config']['local_code_dir'],
            job_description=description,
        )
    else:
        # 常用框架训练作业（保留兼容性）
        if 'framework' not in config:
            raise ValueError("使用常用框架训练作业时必须在配置文件中指定 framework 配置")

        # 从配置文件读取训练参数
        # 优先使用hyperparameters，如果没有则使用parameters
        if 'hyperparameters' in config:
            parameters = convert_hyperparameters_to_parameters(config)
            print(f"使用hyperparameters生成的parameters: {parameters}")
        else:
            raise ValueError("使用常用框架训练作业时必须在配置文件中指定 hyperparameters 配置")

        # 输出配置
        outputs = []
        for output in config.get('outputs', []):
            outputs.append(OutputData(obs_path=output['obs_path'], name=output['name']))

        estimator = Estimator(
            session=session,
            training_files=training_files,
            outputs=outputs,
            parameters=parameters,
            framework_type=config['framework']['type'],
            framework_version=config['framework']['version'],
            train_instance_type=config['training_config']['train_instance_type'],
            train_instance_count=config['training_config']['train_instance_count'],
            pool_id=pool_id,
            log_url=config['training_config']['log_url'],
            env_variables=config.get('environment_variables', {}),
            working_dir=config['training_config']['working_dir'],
            local_code_dir=config['training_config']['local_code_dir'],
            job_description=config['training_config']['job_description'],
        )


    job_instance = estimator.fit(
        inputs=inputs,
        job_name=job_name,
        # experiment_name=config['training_config']['experiment_name']
    )

    return job_instance


def main():
    parser = argparse.ArgumentParser(description='ModelArts Training Job Manager')
    parser.add_argument('--config', default='modelarts_config.json', help='配置文件路径')
    parser.add_argument('--job_name', help='训练作业名称（可选，默认自动生成）')
    parser.add_argument('--pool_id', help='专属资源池ID（覆盖配置文件）')
    parser.add_argument('--code_dir', help='代码目录OBS路径（覆盖配置文件）')
    parser.add_argument('--boot_file', help='启动文件名（覆盖配置文件）')
    parser.add_argument('--input_path', help='输入数据OBS路径（覆盖配置文件）')
    parser.add_argument('--output_path', help='输出数据OBS路径（覆盖配置文件）')
    parser.add_argument('--use_framework', action='store_true', help='使用常用框架训练作业（默认使用自定义镜像）')
    parser.add_argument('--user_image_url', help='自定义镜像地址（覆盖配置文件）')
    parser.add_argument('--user_command', help='自定义启动命令（覆盖配置文件）')
    parser.add_argument('--description', help='实验描述（作为 description 初始值）')
    parser.add_argument('--debug', action='store_true', help='Debug模式')

    args = parser.parse_args()

    try:
        # 加载配置文件
        config = load_config(args.config)

        # 提交训练作业
        job_instance = submit_training_job(
            config=config,
            config_file=args.config,
            job_name=args.job_name,
            use_custom_image=not args.use_framework,  # 默认使用自定义镜像
            debug=args.debug,
            description_prefix=args.description,
            pool_id=args.pool_id,
            code_dir=args.code_dir,
            boot_file=args.boot_file,
            input_path=args.input_path,
            output_path=args.output_path,
            user_image_url=args.user_image_url,
            user_command=args.user_command,
        )

        print(f"✓ 训练作业提交成功! ID: {job_instance.job_id}")

    except FileNotFoundError as e:
        print(f"错误: {e}")
        exit(1)
    except Exception as e:
        error_msg = str(e)
        if "403" in error_msg and "Forbidden" in error_msg:
            print(f"✗ 权限错误: {e}")
            print("可能的原因:")
            print("1. 无权限使用指定的专属资源池")
            print("2. 账号或用户权限不足")
            print("3. 专属资源池ID不正确")
            print("解决方案:")
            print("1. 检查专属资源池ID是否正确")
            print("2. 联系管理员确认权限")
            print("3. 尝试使用其他可用的专属资源池")
        elif "Pool" in error_msg and "not authorized" in error_msg:
            print(f"✗ 专属资源池权限错误: {e}")
            print("解决方案:")
            print("1. 确认专属资源池ID是否正确")
            print("2. 联系管理员分配专属资源池权限")
            print("3. 检查账号是否有使用该专属资源池的权限")
        else:
            print(f"✗ 提交训练作业时出错: {e}")
        exit(1)


if __name__ == "__main__":
    main()
