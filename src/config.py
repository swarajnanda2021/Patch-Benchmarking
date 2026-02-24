import os
import yaml
import copy


HARDCODED_DEFAULTS = {
    'feature_dim': 768,
    'checkpoint_interval': 10000,
    'include_final': True,
    'seed': 42,

    'skip': {
        'task_agnostic': True,
        'segmentation': False,
    },

    'datasets': {
        'classification': ['PCam', 'MHIST', 'BRACS', 'MiDOG'],
        'segmentation': ['PanNuke'],
    },

    'num_classes': {
        'PCam': 2,
        'MHIST': 2,
        'CRC': 9,
        'BRACS': 7,
        'MiDOG': 2,
        'BCSS': 22,
    },

    'magnifications': {
        'PanNuke': '40x',
        'MonuSeg': '40x',
        'GLAS': '40x',
        'BCSS': '40x',
    },

    'normalization': {
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225],
    },

    'classification': {
        'monte_carlo_iterations': 10,
        'weight_decay_values': [1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        'learning_rate': 0.1,
        'early_stop_patience': 10,
        'max_epochs': 100,
        'batch_size': 64,
    },

    'segmentation_training': {
        'learning_rate': 5e-5,
        'weight_decay': 1e-5,
        'early_stop_patience': 10,
        'max_epochs': 100,
        'val_split': 0.2,
        'batch_size': 8,
    },

    'feature_extraction': {
        'batch_size': 64,
        'num_workers': 4,
    },

    'augmentation': {
        'sample_size': 1000,
        'augmentations_per_image': 50,
        'global_size': 224,
        'local_size': 96,
        'n_local_crops': 1,
        'global_crop_scale': [0.4, 1.0],
        'local_crop_scale': [0.05, 0.4],
    },

    'convergence': {
        'start_size': 10000,
        'step_size': 1000,
        'threshold': 0.001,
        'min_steps': 5,
        'confidence_level': 0.95,
        'bootstrap_samples': 20,
    },

    'dataset_paths': {},
    'output_base_dir': '',
}


def deep_merge(base, override):
    """Recursively merge override dict into base dict. Override wins."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_yaml(path):
    """Safe YAML loading with missing-file warning."""
    if not os.path.exists(path):
        print(f"Warning: Config file not found: {path}")
        return {}
    with open(path, 'r') as f:
        data = yaml.safe_load(f)
    return data if data is not None else {}


def apply_cli_overrides(config, overrides_list):
    """Apply dot-notation key=value overrides to config.

    Example: apply_cli_overrides(config, ["skip.task_agnostic=false"])
    """
    for override in overrides_list:
        if '=' not in override:
            print(f"Warning: Invalid override format '{override}', expected key=value")
            continue
        key_path, value_str = override.split('=', 1)
        keys = key_path.split('.')

        # Parse value
        value_lower = value_str.lower()
        if value_lower == 'true':
            value = True
        elif value_lower == 'false':
            value = False
        elif value_lower == 'none' or value_lower == 'null':
            value = None
        else:
            try:
                value = int(value_str)
            except ValueError:
                try:
                    value = float(value_str)
                except ValueError:
                    value = value_str

        # Navigate to the nested key and set value
        d = config
        for k in keys[:-1]:
            if k not in d:
                d[k] = {}
            d = d[k]
        d[keys[-1]] = value

    return config


def build_datasets_config(config):
    """Constructs the datasets config dict from the merged config.

    Returns:
        {
            'classification': {'PCam': {'path': ..., 'num_classes': 2}, ...},
            'segmentation': {'PanNuke': {'path': ..., 'magnification': '40x'}, ...}
        }
    """
    datasets = {'classification': {}, 'segmentation': {}}
    dataset_paths = config.get('dataset_paths', {})
    num_classes = config.get('num_classes', {})
    magnifications = config.get('magnifications', {})

    # Build classification datasets
    for name in config.get('datasets', {}).get('classification', []):
        path = dataset_paths.get(name, '')
        if path:
            datasets['classification'][name] = {
                'path': path,
                'num_classes': num_classes.get(name, 2),
            }
        else:
            print(f"Warning: No path configured for classification dataset '{name}', skipping")

    # Build segmentation datasets
    skip_seg = config.get('skip', {}).get('segmentation', False)
    if not skip_seg:
        for name in config.get('datasets', {}).get('segmentation', []):
            path = dataset_paths.get(name, '')
            if path:
                datasets['segmentation'][name] = {
                    'path': path,
                    'magnification': magnifications.get(name, '40x'),
                    'num_classes': num_classes.get(name, 2),
                }
            else:
                print(f"Warning: No path configured for segmentation dataset '{name}', skipping")

    return datasets


def load_run_config(run_name, cluster_path, runs_path, cli_overrides=None):
    """Main entry point: load and merge config for a specific run.

    Merge hierarchy:
    1. HARDCODED_DEFAULTS
    2. cluster.yaml
    3. runs.yaml -> defaults
    4. runs.yaml -> runs.<run_name>
    5. CLI overrides

    Returns: fully merged config dict
    """
    # Layer 1: hardcoded defaults
    config = copy.deepcopy(HARDCODED_DEFAULTS)

    # Layer 2: cluster config
    cluster_config = load_yaml(cluster_path)
    config = deep_merge(config, cluster_config)

    # Layer 3: runs.yaml defaults
    runs_data = load_yaml(runs_path)
    runs_defaults = runs_data.get('defaults', {})
    config = deep_merge(config, runs_defaults)

    # Layer 4: run-specific overrides
    runs = runs_data.get('runs', {})
    if run_name not in runs:
        raise ValueError(f"Run '{run_name}' not found in {runs_path}. Available runs: {list(runs.keys())}")
    run_config = runs[run_name]
    config = deep_merge(config, run_config)

    # Layer 5: CLI overrides
    if cli_overrides:
        config = apply_cli_overrides(config, cli_overrides)

    # Set run_name and auto-construct output_dir
    config['run_name'] = run_name
    output_base = config.get('output_base_dir', '')
    if output_base:
        config['output_dir'] = os.path.join(output_base, run_name)
    else:
        config['output_dir'] = run_name

    # Build datasets config
    config['datasets_config'] = build_datasets_config(config)

    return config


def get_all_run_names(runs_path):
    """List available run names from runs.yaml."""
    runs_data = load_yaml(runs_path)
    runs = runs_data.get('runs', {})
    return list(runs.keys())
