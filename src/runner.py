import os
import gc
import json
import logging
import traceback
from datetime import datetime

import torch
import torch.multiprocessing as mp
import numpy as np
from torchvision import transforms

from benchmarking.src.backbone import load_dino_backbone, set_seed
from benchmarking.src.feature_extraction import (
    extract_dataset_features, extract_augmentation_features
)
from benchmarking.src.classification import evaluate_classification_dataset_monte_carlo
from benchmarking.src.segmentation import (
    evaluate_segmentation_dataset, evaluate_semantic_segmentation_dataset
)
from benchmarking.src.task_agnostic import calculate_combined_task_agnostic_metrics
from benchmarking.src.summary import create_summary_tables

from benchmarking.datasets import (
    MHISTDataset, CRCDataset, PCamDataset, BRACSDataset, MiDOGDataset,
    PanNukeDataset, MonuSegDataset, GLASDataset, BCSSDataset,
    SynchronizedTransform,
)


def extract_and_evaluate_features(
    checkpoint_path,
    output_dir,
    datasets_config,
    device,
    cfg
):
    """
    Extract features from a single checkpoint without using distributed processing.
    """
    checkpoint_name = os.path.basename(checkpoint_path)
    if checkpoint_name == 'checkpoint.pth':
        iteration = 'final'
    else:
        iteration = checkpoint_name.split('_')[-1].split('.')[0]

    print(f"Processing checkpoint: {checkpoint_path} (Iteration: {iteration})")

    checkpoint_output_dir = os.path.join(output_dir, f"iteration_{iteration}")
    os.makedirs(checkpoint_output_dir, exist_ok=True)

    log_file = os.path.join(checkpoint_output_dir, "processing_log.txt")

    final_metrics_path = os.path.join(checkpoint_output_dir, "all_metrics.json")
    if os.path.exists(final_metrics_path):
        print(f"Checkpoint {iteration} already fully processed, skipping")
        with open(log_file, 'a') as f:
            f.write(f"{datetime.now()} - Checkpoint {iteration} already fully processed\n")
        return checkpoint_output_dir

    try:
        backbone = load_dino_backbone(checkpoint_path, device)
        with open(log_file, 'a') as f:
            f.write(f"{datetime.now()} - Loaded backbone for iteration {iteration}\n")
    except Exception as e:
        print(f"Error loading backbone: {e}")
        with open(log_file, 'a') as f:
            f.write(f"{datetime.now()} - Error loading backbone: {e}\n")
        return checkpoint_output_dir

    all_features = {}
    all_aug_features = {}

    # Check if we should skip task-agnostic metrics
    skip_task_agnostic = cfg.get('skip', {}).get('task_agnostic', False)

    # Get config sections
    norm_cfg = cfg.get('normalization', {})
    normalize_mean = norm_cfg.get('mean', [0.485, 0.456, 0.406])
    normalize_std = norm_cfg.get('std', [0.229, 0.224, 0.225])

    fe_cfg = cfg.get('feature_extraction', {})
    batch_size = fe_cfg.get('batch_size', 64)
    num_workers = fe_cfg.get('num_workers', 4)

    aug_cfg = cfg.get('augmentation', {})
    global_size = aug_cfg.get('global_size', 224)
    local_size = aug_cfg.get('local_size', 96)

    cls_cfg = cfg.get('classification', {})
    seg_cfg = cfg.get('segmentation_training', {})
    conv_cfg = cfg.get('convergence', {})

    # Process classification datasets
    for dataset_name, dataset_config in datasets_config['classification'].items():
        with open(log_file, 'a') as f:
            f.write(f"{datetime.now()} - Starting processing of {dataset_name}\n")

        try:
            transform = transforms.Compose([
                transforms.Resize((global_size, global_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=normalize_mean, std=normalize_std)
            ])

            if dataset_name == 'MHIST':
                dataset_class = MHISTDataset
            elif dataset_name == 'CRC':
                dataset_class = CRCDataset
            elif dataset_name == 'PCam':
                dataset_class = PCamDataset
            elif dataset_name == 'BRACS':
                dataset_class = BRACSDataset
            elif dataset_name == 'MiDOG':
                dataset_class = MiDOGDataset
            else:
                print(f"Unknown classification dataset: {dataset_name}")
                continue

            full_dataset = dataset_class(
                root_dir=dataset_config['path'],
                split='all',
                transform=transform
            )

            features_path = os.path.join(checkpoint_output_dir, f"{dataset_name}_all_features.pt")
            aug_features_path = os.path.join(checkpoint_output_dir, f"{dataset_name}_augmentation_features.pt")

            with open(log_file, 'a') as f:
                f.write(f"{datetime.now()} - Extracting {dataset_name} features (all splits combined)\n")

            features, labels = extract_dataset_features(
                backbone,
                full_dataset,
                batch_size=batch_size,
                num_workers=num_workers,
                device=device,
                save_path=features_path,
                desc=f"Extracting {dataset_name} features"
            )

            # Only extract augmentation features if task-agnostic metrics are needed
            if not skip_task_agnostic:
                with open(log_file, 'a') as f:
                    f.write(f"{datetime.now()} - Extracting {dataset_name} augmentation features\n")

                aug_features = extract_augmentation_features(
                    backbone,
                    full_dataset,
                    sample_size=aug_cfg.get('sample_size', 1000),
                    augmentations_per_image=aug_cfg.get('augmentations_per_image', 50),
                    global_size=global_size,
                    local_size=local_size,
                    n_local_crops=aug_cfg.get('n_local_crops', 1),
                    global_crop_scale=aug_cfg.get('global_crop_scale', [0.4, 1.0]),
                    local_crop_scale=aug_cfg.get('local_crop_scale', [0.05, 0.4]),
                    normalize_mean=normalize_mean,
                    normalize_std=normalize_std,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    device=device,
                    save_path=aug_features_path
                )
                all_aug_features[dataset_name] = aug_features
            else:
                with open(log_file, 'a') as f:
                    f.write(f"{datetime.now()} - Skipping {dataset_name} augmentation features (task_agnostic skipped)\n")

            all_features[dataset_name] = features

            # Evaluate using Monte Carlo cross-validation
            monte_carlo_metrics_file = os.path.join(checkpoint_output_dir, f"{dataset_name}_monte_carlo_metrics.json")

            with open(log_file, 'a') as f:
                f.write(f"{datetime.now()} - Running {dataset_name} Monte Carlo evaluation\n")

            monte_carlo_metrics = evaluate_classification_dataset_monte_carlo(
                features,
                labels,
                num_classes=dataset_config['num_classes'],
                device=device,
                seed=cfg.get('seed', 42),
                n_iterations=cls_cfg.get('monte_carlo_iterations', 10),
                weight_decay_values=cls_cfg.get('weight_decay_values', [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]),
                learning_rate=cls_cfg.get('learning_rate', 0.1),
                early_stop_patience=cls_cfg.get('early_stop_patience', 10),
                max_epochs=cls_cfg.get('max_epochs', 100),
                batch_size=cls_cfg.get('batch_size', 64),
                metrics_file=monte_carlo_metrics_file
            )

            with open(log_file, 'a') as f:
                f.write(f"{datetime.now()} - Completed processing of {dataset_name}\n")

        except Exception as e:
            print(f"Error processing {dataset_name}: {e}")
            with open(log_file, 'a') as f:
                f.write(f"{datetime.now()} - Error processing {dataset_name}: {e}\n")
                f.write(traceback.format_exc())
            continue

        torch.cuda.empty_cache()
        gc.collect()

    # Process segmentation datasets
    for dataset_name, dataset_config in datasets_config['segmentation'].items():
        with open(log_file, 'a') as f:
            f.write(f"{datetime.now()} - Starting processing of {dataset_name} segmentation\n")

        try:
            transform_settings = {
                "RandomRotate90": {"p": 0.5},
                "HorizontalFlip": {"p": 0.5},
                "VerticalFlip": {"p": 0.5},
                "Downscale": {"p": 0.15, "scale": 0.5},
                "Blur": {"p": 0.2, "blur_limit": 3},
                "ColorJitter": {"p": 0.2},
                "normalize": {"mean": normalize_mean, "std": normalize_std}
            }

            val_transform_settings = {
                "normalize": {"mean": normalize_mean, "std": normalize_std}
            }

            if dataset_config['magnification'] == '20x':
                img_size = local_size
            else:
                img_size = global_size

            train_transform = SynchronizedTransform(transform_settings, input_shape=img_size)
            val_transform = SynchronizedTransform(val_transform_settings, input_shape=img_size)

            if dataset_name == 'PanNuke':
                dataset_class = PanNukeDataset
            elif dataset_name == 'MonuSeg':
                dataset_class = MonuSegDataset
            elif dataset_name == 'GLAS':
                dataset_class = GLASDataset
            elif dataset_name == 'BCSS':
                dataset_class = BCSSDataset
            else:
                print(f"Unknown segmentation dataset: {dataset_name}")
                continue

            if dataset_name == 'BCSS':
                test_dataset = dataset_class(
                    data_dir=dataset_config['path'], split='test',
                    crop_size=img_size, transform=val_transform
                )
                train_dataset = dataset_class(
                    data_dir=dataset_config['path'], split='train',
                    crop_size=img_size, transform=train_transform
                )
            elif dataset_name == 'GLAS':
                test_dataset = dataset_class(
                    data_dir=dataset_config['path'], split='test',
                    crop_size=img_size, transform=val_transform
                )
                train_dataset = dataset_class(
                    data_dir=dataset_config['path'], split='train',
                    crop_size=img_size, transform=train_transform
                )
            else:
                test_dataset = dataset_class(
                    data_dir=dataset_config['path'], split='Test',
                    magnification=dataset_config['magnification'], transform=val_transform
                )
                train_dataset = dataset_class(
                    data_dir=dataset_config['path'], split='Training',
                    magnification=dataset_config['magnification'], transform=train_transform
                )

            seg_metrics_file = os.path.join(checkpoint_output_dir, f"{dataset_name}_segmentation_metrics.json")

            with open(log_file, 'a') as f:
                f.write(f"{datetime.now()} - Running {dataset_name} segmentation evaluation\n")

            if dataset_name == 'BCSS':
                seg_metrics = evaluate_semantic_segmentation_dataset(
                    backbone, train_dataset, test_dataset,
                    num_classes=dataset_config['num_classes'],
                    batch_size=batch_size // 8,
                    num_workers=num_workers,
                    device=device,
                    feature_dim=cfg.get('feature_dim', 768),
                    magnification=dataset_config['magnification'],
                    exclude_classes=[0, 7],
                    save_path=None,
                    val_split=seg_cfg.get('val_split', 0.2),
                    learning_rate=seg_cfg.get('learning_rate', 5e-5),
                    weight_decay=seg_cfg.get('weight_decay', 1e-5),
                    early_stop_patience=seg_cfg.get('early_stop_patience', 10),
                    max_epochs=seg_cfg.get('max_epochs', 100),
                    metrics_file=seg_metrics_file
                )
            else:
                seg_metrics = evaluate_segmentation_dataset(
                    backbone, train_dataset, test_dataset,
                    batch_size=batch_size // 8,
                    num_workers=num_workers,
                    device=device,
                    feature_dim=cfg.get('feature_dim', 768),
                    magnification=dataset_config['magnification'],
                    dataset_name=dataset_name,
                    save_path=None,
                    val_split=seg_cfg.get('val_split', 0.2),
                    learning_rate=seg_cfg.get('learning_rate', 5e-5),
                    weight_decay=seg_cfg.get('weight_decay', 1e-5),
                    early_stop_patience=seg_cfg.get('early_stop_patience', 10),
                    max_epochs=seg_cfg.get('max_epochs', 100),
                    metrics_file=seg_metrics_file
                )

            with open(log_file, 'a') as f:
                f.write(f"{datetime.now()} - Completed processing of {dataset_name} segmentation\n")

        except Exception as e:
            print(f"Error processing {dataset_name} segmentation: {e}")
            with open(log_file, 'a') as f:
                f.write(f"{datetime.now()} - Error processing {dataset_name} segmentation: {e}\n")
                f.write(traceback.format_exc())
            continue

        torch.cuda.empty_cache()
        gc.collect()

    # Calculate combined task-agnostic metrics (only if not skipped)
    if not skip_task_agnostic:
        ta_metrics_dir = os.path.join(checkpoint_output_dir, "task_agnostic_metrics")
        os.makedirs(ta_metrics_dir, exist_ok=True)

        ta_metrics_file = os.path.join(ta_metrics_dir, "task_agnostic_metrics.json")

        with open(log_file, 'a') as f:
            f.write(f"{datetime.now()} - Calculating task-agnostic metrics\n")

        try:
            ta_metrics = calculate_combined_task_agnostic_metrics(
                all_features=all_features,
                all_aug_features=all_aug_features,
                output_dir=checkpoint_output_dir,
                start_size=conv_cfg.get('start_size', 10000),
                step_size=conv_cfg.get('step_size', 1000),
                convergence_threshold=conv_cfg.get('threshold', 0.001),
                convergence_min_steps=conv_cfg.get('min_steps', 5),
                confidence_level=conv_cfg.get('confidence_level', 0.95),
                bootstrap_samples=conv_cfg.get('bootstrap_samples', 20),
                max_features=50000,
                lidar_step_size_images=10,
                lidar_step_size_augs=5,
                metrics_file=ta_metrics_file
            )
        except Exception as e:
            print(f"Error calculating task-agnostic metrics: {e}")
            with open(log_file, 'a') as f:
                f.write(f"{datetime.now()} - Error calculating task-agnostic metrics: {e}\n")
                f.write(traceback.format_exc())
    else:
        with open(log_file, 'a') as f:
            f.write(f"{datetime.now()} - Skipping task-agnostic metrics (skip.task_agnostic flag set)\n")
        print("Skipping task-agnostic metrics calculation (skip.task_agnostic flag set)")

    # Collect and save all metrics
    try:
        all_metrics = {}

        for dataset_name in datasets_config['classification']:
            all_metrics[dataset_name] = {}
            monte_carlo_metrics_file = os.path.join(checkpoint_output_dir, f"{dataset_name}_monte_carlo_metrics.json")
            if os.path.exists(monte_carlo_metrics_file):
                with open(monte_carlo_metrics_file, 'r') as f:
                    all_metrics[dataset_name]['monte_carlo'] = json.load(f)

        for dataset_name in datasets_config['segmentation']:
            all_metrics[dataset_name] = {}
            seg_metrics_file = os.path.join(checkpoint_output_dir, f"{dataset_name}_segmentation_metrics.json")
            if os.path.exists(seg_metrics_file):
                with open(seg_metrics_file, 'r') as f:
                    all_metrics[dataset_name]['segmentation'] = json.load(f)

        # Only include task-agnostic metrics if they were calculated
        if not skip_task_agnostic:
            all_metrics['task_agnostic'] = {}
            ta_metrics_file = os.path.join(checkpoint_output_dir, "task_agnostic_metrics", "task_agnostic_metrics.json")
            if os.path.exists(ta_metrics_file):
                with open(ta_metrics_file, 'r') as f:
                    all_metrics['task_agnostic'] = json.load(f)

        with open(final_metrics_path, 'w') as f:
            json.dump(all_metrics, f, indent=2)

        with open(log_file, 'a') as f:
            f.write(f"{datetime.now()} - Successfully saved all metrics\n")

    except Exception as e:
        print(f"Error saving all metrics: {e}")
        with open(log_file, 'a') as f:
            f.write(f"{datetime.now()} - Error saving all metrics: {e}\n")
            f.write(traceback.format_exc())

    del backbone
    torch.cuda.empty_cache()
    gc.collect()

    with open(log_file, 'a') as f:
        f.write(f"{datetime.now()} - Completed processing of checkpoint {iteration}\n")

    return checkpoint_output_dir


def worker_process(gpu_id, checkpoints, output_dir, datasets_config, cfg):
    """
    Worker process to handle a subset of checkpoints on a specific GPU.
    """
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
        device = torch.device(f'cuda:{gpu_id}')
    else:
        device = torch.device('cpu')

    log_dir = os.path.join(output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    worker_log_file = os.path.join(log_dir, f"gpu_{gpu_id}_processing.log")

    file_handler = logging.FileHandler(worker_log_file)
    file_handler.setFormatter(logging.Formatter(
        f'%(asctime)s [GPU {gpu_id}] %(levelname)s: %(message)s'
    ))

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(
        f'%(asctime)s [GPU {gpu_id}] %(levelname)s: %(message)s'
    ))

    worker_logger = logging.getLogger(f'worker_{gpu_id}')
    worker_logger.setLevel(logging.INFO)
    worker_logger.addHandler(file_handler)
    worker_logger.addHandler(console_handler)

    worker_logger.info(f"Worker process starting on device: {device}")
    if torch.cuda.is_available():
        worker_logger.info(f"CUDA device: {torch.cuda.get_device_name(device)}")
        worker_logger.info(f"CUDA memory: {torch.cuda.get_device_properties(device).total_memory / 1e9:.2f} GB total")

    worker_logger.info(f"Processing {len(checkpoints)} checkpoints")

    processed_checkpoints = []
    for checkpoint_idx, checkpoint in enumerate(checkpoints):
        try:
            checkpoint_name = os.path.basename(checkpoint)
            worker_logger.info(f"Starting processing of checkpoint {checkpoint_idx+1}/{len(checkpoints)}: {checkpoint_name}")

            if checkpoint_name == 'checkpoint.pth':
                iteration = 'final'
            else:
                iteration = checkpoint_name.split('_')[-1].split('.')[0]

            checkpoint_output_dir = os.path.join(output_dir, f"iteration_{iteration}")
            os.makedirs(checkpoint_output_dir, exist_ok=True)

            log_file = os.path.join(checkpoint_output_dir, f"processing_log_gpu_{gpu_id}.txt")

            final_metrics_path = os.path.join(checkpoint_output_dir, "all_metrics.json")
            if os.path.exists(final_metrics_path):
                worker_logger.info(f"Checkpoint {iteration} already fully processed, skipping")
                with open(log_file, 'a') as f:
                    f.write(f"{datetime.now()} - Checkpoint {iteration} already fully processed\n")
                processed_checkpoints.append(checkpoint_output_dir)
                continue

            checkpoint_dir = extract_and_evaluate_features(
                checkpoint,
                output_dir,
                datasets_config,
                device,
                cfg
            )

            processed_checkpoints.append(checkpoint_dir)

            torch.cuda.empty_cache()
            gc.collect()

            if torch.cuda.is_available():
                memory_allocated = torch.cuda.memory_allocated(device) / (1024 ** 3)
                memory_reserved = torch.cuda.memory_reserved(device) / (1024 ** 3)
                worker_logger.info(f"GPU memory after cleanup: Allocated {memory_allocated:.2f} GB, Reserved {memory_reserved:.2f} GB")

            worker_logger.info(f"Completed processing of checkpoint {checkpoint_idx+1}/{len(checkpoints)}: {checkpoint_name}")

        except Exception as e:
            worker_logger.error(f"Error processing checkpoint {checkpoint}: {e}")
            worker_logger.error(traceback.format_exc())

    completion_file = os.path.join(output_dir, f"gpu_{gpu_id}_complete")
    with open(completion_file, "w") as f:
        f.write("done")

    worker_logger.info(f"Worker {gpu_id} has completed processing all assigned checkpoints")
    return processed_checkpoints


def run_benchmarks(config):
    """
    Main entry point: coordinate benchmark processing across multiple GPUs.

    Args:
        config: Fully merged config dict from load_run_config()
    """
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    set_seed(config.get('seed', 42))

    output_dir = config['output_dir']
    os.makedirs(output_dir, exist_ok=True)
    log_dir = os.path.join(output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    logging_format = '%(asctime)s [Main] %(levelname)s: %(message)s'
    logging.basicConfig(
        filename=os.path.join(log_dir, "main_process.log"),
        level=logging.INFO,
        format=logging_format,
        filemode='a'
    )
    logger = logging.getLogger('main')
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter(logging_format))
    logger.addHandler(console)

    logger.info(f"Starting benchmarking for run: {config.get('run_name', 'unknown')}")

    # Log whether task-agnostic metrics are being skipped
    skip_ta = config.get('skip', {}).get('task_agnostic', False)
    if skip_ta:
        logger.info("Task-agnostic metrics (RankMe, CLID, Alpha-ReQ, LiDAR) will be SKIPPED")
    else:
        logger.info("Task-agnostic metrics (RankMe, CLID, Alpha-ReQ, LiDAR) will be calculated")

    skip_seg = config.get('skip', {}).get('segmentation', False)
    if skip_seg:
        logger.info("Segmentation evaluation will be SKIPPED")

    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        logger.warning("No GPUs available, using CPU instead")
        num_gpus = 1

    logger.info(f"Found {num_gpus} GPUs for processing")
    for i in range(num_gpus):
        if torch.cuda.is_available():
            logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    # Find checkpoints
    checkpoint_dir = config.get('checkpoint_dir', '')
    interval = config.get('checkpoint_interval', 10000)
    include_final = config.get('include_final', True)

    checkpoints = []
    if os.path.isdir(checkpoint_dir):
        for checkpoint_file in sorted(os.listdir(checkpoint_dir)):
            if checkpoint_file.startswith('checkpoint_iter_'):
                iteration = int(checkpoint_file.split('_')[-1].split('.')[0])
                if iteration % interval == 0 and iteration > 0:
                    checkpoints.append(os.path.join(checkpoint_dir, checkpoint_file))

        if include_final:
            final_checkpoint = os.path.join(checkpoint_dir, 'checkpoint.pth')
            if os.path.exists(final_checkpoint):
                checkpoints.append(final_checkpoint)
    else:
        logger.error(f"Checkpoint directory not found: {checkpoint_dir}")

    logger.info(f"Found {len(checkpoints)} total checkpoints to process")

    # Use datasets_config built by config module
    datasets_config = config.get('datasets_config', {'classification': {}, 'segmentation': {}})

    # Divide checkpoints among GPUs
    checkpoint_groups = [[] for _ in range(num_gpus)]
    for i, checkpoint in enumerate(checkpoints):
        checkpoint_groups[i % num_gpus].append(checkpoint)

    for gpu_id in range(num_gpus):
        logger.info(f"GPU {gpu_id} will process {len(checkpoint_groups[gpu_id])} checkpoints")
        for cp in checkpoint_groups[gpu_id]:
            logger.info(f"  - {os.path.basename(cp)}")

    # Clear any existing completion files
    for gpu_id in range(num_gpus):
        completion_file = os.path.join(output_dir, f"gpu_{gpu_id}_complete")
        if os.path.exists(completion_file):
            os.remove(completion_file)
            logger.info(f"Removed existing completion file for GPU {gpu_id}")

    # Start worker processes
    processes = []
    for gpu_id in range(num_gpus):
        if len(checkpoint_groups[gpu_id]) > 0:
            p = mp.Process(
                target=worker_process,
                args=(
                    gpu_id,
                    checkpoint_groups[gpu_id],
                    output_dir,
                    datasets_config,
                    config
                )
            )
            p.start()
            processes.append(p)
            logger.info(f"Started worker process for GPU {gpu_id} (PID: {p.pid})")

    # Wait for all processes to complete
    for p in processes:
        p.join()

    # Check if all GPUs completed successfully
    all_complete = True
    for gpu_id in range(num_gpus):
        if len(checkpoint_groups[gpu_id]) > 0:
            completion_file = os.path.join(output_dir, f"gpu_{gpu_id}_complete")
            if not os.path.exists(completion_file):
                all_complete = False
                logger.warning(f"Worker for GPU {gpu_id} did not complete successfully")

    if all_complete:
        logger.info("All worker processes completed successfully")
        logger.info("Creating summary tables...")
        try:
            create_summary_tables(output_dir)
            logger.info("Summary tables created successfully")
        except Exception as e:
            logger.error(f"Error creating summaries: {e}")
            logger.error(traceback.format_exc())
    else:
        logger.warning("Some worker processes did not complete. Skipping summary tables.")

    logger.info("Benchmarking completed")
