import os
import gc
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

from benchmarking.src.metrics import (
    compute_rankme, compute_clid, compute_alphareq, compute_lidar
)

# Backward-compatible aliases
calculate_rankme_metric = compute_rankme
calculate_clid_metric = compute_clid
calculate_alphareq_metric = compute_alphareq
calculate_lidar_metric = compute_lidar


class AdvancedConvergenceTesting:
    """
    Class for advanced convergence testing of representation metrics.
    Uses consistent bootstrapping for all statistics to avoid CI/mean inconsistency.
    """
    def __init__(
        self,
        metric_name,
        start_size=5000,
        step_size=1000,
        min_steps=5,
        convergence_threshold=1e-3,
        confidence_level=0.95,
        bootstrap_samples=100,
        max_features=None
    ):
        self.metric_name = metric_name
        self.start_size = start_size
        self.step_size = step_size
        self.min_steps = min_steps
        self.convergence_threshold = convergence_threshold
        self.confidence_level = confidence_level
        self.bootstrap_samples = bootstrap_samples
        self.max_features = max_features

        self.convergence_results = []
        self.bootstrap_statistics = []
        self.is_converged = False
        self.converged_at_size = 0
        self.rng = np.random.RandomState(42)

    def _run_bootstrap(self, metric_fn, features, sample_size, n_samples):
        from joblib import Parallel, delayed

        def sample_and_compute_regular(features, metric_fn, random_seed, sample_size):
            rng = np.random.RandomState(random_seed)
            indices = rng.choice(sample_size, size=sample_size, replace=True)
            bootstrap_sampled = features[:sample_size][indices]
            return metric_fn(bootstrap_sampled)

        def sample_and_compute_dict(features, metric_fn, random_seed, sample_size):
            rng = np.random.RandomState(random_seed)
            bootstrap_sampled = {}
            for key, feats in features.items():
                effective_size = min(sample_size, len(feats))
                if effective_size > 0:
                    indices = rng.choice(effective_size, size=effective_size, replace=True)
                    bootstrap_sampled[key] = feats[:effective_size][indices]
                else:
                    bootstrap_sampled[key] = feats
            return metric_fn(bootstrap_sampled)

        random_seeds = [self.rng.randint(0, 2**32-1) for _ in range(n_samples)]

        if isinstance(features, dict):
            bootstrap_values = Parallel(n_jobs=-1)(
                delayed(sample_and_compute_dict)(features, metric_fn, seed, sample_size)
                for seed in random_seeds
            )
        else:
            bootstrap_values = Parallel(n_jobs=-1)(
                delayed(sample_and_compute_regular)(features, metric_fn, seed, sample_size)
                for seed in random_seeds
            )

        bootstrap_values = np.array(bootstrap_values)
        bootstrap_mean = np.mean(bootstrap_values)
        bootstrap_std = np.std(bootstrap_values)

        sorted_values = np.sort(bootstrap_values)
        lower_idx = int((1 - self.confidence_level) / 2 * len(sorted_values))
        upper_idx = int((1 - (1 - self.confidence_level) / 2) * len(sorted_values)) - 1
        ci_lower = sorted_values[lower_idx]
        ci_upper = sorted_values[upper_idx]

        return {
            'mean': bootstrap_mean, 'std': bootstrap_std,
            'ci_lower': ci_lower, 'ci_upper': ci_upper, 'values': bootstrap_values
        }

    def _check_convergence(self):
        if len(self.bootstrap_statistics) <= self.min_steps:
            return False

        recent_means = [stats['mean'] for stats in self.bootstrap_statistics[-self.min_steps:]]
        mean_stability = np.std(recent_means)

        recent_ci_lowers = [stats['ci_lower'] for stats in self.bootstrap_statistics[-self.min_steps:]]
        recent_ci_uppers = [stats['ci_upper'] for stats in self.bootstrap_statistics[-self.min_steps:]]

        ci_range_stability = 0
        if len(recent_ci_lowers) > 1 and len(recent_ci_uppers) > 1:
            ci_lower_stability = max(abs(np.diff(recent_ci_lowers)))
            ci_upper_stability = max(abs(np.diff(recent_ci_uppers)))
            ci_range_stability = ci_lower_stability + ci_upper_stability

        return mean_stability < self.convergence_threshold and ci_range_stability < self.convergence_threshold

    def test_convergence(self, metric_fn, features):
        if self.max_features is not None and isinstance(features, torch.Tensor) and len(features) > self.max_features:
            indices = torch.randperm(len(features))[:self.max_features]
            features = features[indices]

        max_features = len(features)
        sample_sizes = range(self.start_size, max_features + self.step_size, self.step_size)

        if not list(sample_sizes):
            sample_sizes = [min(self.start_size, max_features)]

        progress_bar = tqdm(total=len(sample_sizes), desc=f"Testing convergence for {self.metric_name}")

        for n in sample_sizes:
            n = min(n, max_features)
            bootstrap_stats = self._run_bootstrap(metric_fn, features, n, self.bootstrap_samples)
            direct_value = metric_fn(features[:n])
            self.convergence_results.append((n, direct_value))
            self.bootstrap_statistics.append(bootstrap_stats)

            progress_bar.update(1)

            if self._check_convergence():
                self.is_converged = True
                self.converged_at_size = n
                print(f"{self.metric_name} converged after {len(self.convergence_results)} steps (sample size {n})")
                print(f"  Final bootstrap value: {bootstrap_stats['mean']:.4f}, {self.confidence_level*100:.0f}% CI: "
                      f"[{bootstrap_stats['ci_lower']:.4f}, {bootstrap_stats['ci_upper']:.4f}]")
                break

        progress_bar.close()

        final_stats = self.bootstrap_statistics[-1]

        return {
            'final_value': final_stats['mean'],
            'direct_final_value': self.convergence_results[-1][1],
            'convergence': self.convergence_results,
            'bootstrap_statistics': [{
                'size': self.convergence_results[i][0],
                'mean': stats['mean'], 'std': stats['std'],
                'ci_lower': stats['ci_lower'], 'ci_upper': stats['ci_upper'],
                'values': stats['values'].tolist()
            } for i, stats in enumerate(self.bootstrap_statistics)],
            'mean': final_stats['mean'], 'std': final_stats['std'],
            'ci_lower': final_stats['ci_lower'], 'ci_upper': final_stats['ci_upper'],
            'converged': self.is_converged,
            'converged_at_size': self.converged_at_size if self.is_converged else self.convergence_results[-1][0],
            'final_sample_size': self.convergence_results[-1][0]
        }


class AdvancedLiDARConvergenceTesting:
    """
    Class for advanced LiDAR metric convergence testing with consistent statistics.
    """
    def __init__(
        self,
        step_size_images=50,
        step_size_augs=5,
        min_steps=3,
        convergence_threshold=1e-3,
        confidence_level=0.95,
        bootstrap_samples=50,
        max_images=None,
        max_augs_per_image=None
    ):
        self.step_size_images = step_size_images
        self.step_size_augs = step_size_augs
        self.min_steps = min_steps
        self.convergence_threshold = convergence_threshold
        self.confidence_level = confidence_level
        self.bootstrap_samples = bootstrap_samples
        self.max_images = max_images
        self.max_augs_per_image = max_augs_per_image

        self.convergence_results = []
        self.bootstrap_statistics = []
        self.is_converged = False
        self.converged_at = (0, 0)
        self.rng = np.random.RandomState(42)

    def _run_bootstrap(self, metric_fn, features, n_images, n_augs, n_samples):
        from joblib import Parallel, delayed

        def sample_and_compute(features, metric_fn, random_seed, n_images, n_augs):
            rng = np.random.RandomState(random_seed)
            image_indices = rng.choice(min(n_images, features.shape[0]), size=n_images, replace=True)
            bootstrap_tensor = features[image_indices, :n_augs, :]
            if bootstrap_tensor.shape[0] > 0:
                return metric_fn(bootstrap_tensor)
            else:
                return 0.0

        random_seeds = [self.rng.randint(0, 2**32-1) for _ in range(n_samples)]

        bootstrap_values = Parallel(n_jobs=-1)(
            delayed(sample_and_compute)(features, metric_fn, seed, n_images, n_augs)
            for seed in random_seeds
        )

        if not bootstrap_values:
            return {'mean': 0.0, 'std': 0.0, 'ci_lower': None, 'ci_upper': None, 'values': []}

        bootstrap_values = np.array(bootstrap_values)
        bootstrap_mean = np.mean(bootstrap_values)
        bootstrap_std = np.std(bootstrap_values)

        sorted_values = np.sort(bootstrap_values)
        lower_idx = max(0, int((1 - self.confidence_level) / 2 * len(sorted_values)))
        upper_idx = min(len(sorted_values)-1, int((1 - (1 - self.confidence_level) / 2) * len(sorted_values)))
        ci_lower = sorted_values[lower_idx]
        ci_upper = sorted_values[upper_idx]

        return {
            'mean': bootstrap_mean, 'std': bootstrap_std,
            'ci_lower': ci_lower, 'ci_upper': ci_upper, 'values': bootstrap_values
        }

    def _check_convergence(self):
        if len(self.bootstrap_statistics) <= self.min_steps:
            return False

        recent_means = [stats['mean'] for stats in self.bootstrap_statistics[-self.min_steps:]]
        mean_stability = np.std(recent_means)

        recent_ci_lowers = [stats['ci_lower'] for stats in self.bootstrap_statistics[-self.min_steps:]
                           if stats['ci_lower'] is not None]
        recent_ci_uppers = [stats['ci_upper'] for stats in self.bootstrap_statistics[-self.min_steps:]
                           if stats['ci_upper'] is not None]

        ci_range_stability = 0
        if len(recent_ci_lowers) > 1 and len(recent_ci_uppers) > 1:
            ci_lower_stability = max(abs(np.diff(recent_ci_lowers)))
            ci_upper_stability = max(abs(np.diff(recent_ci_uppers)))
            ci_range_stability = ci_lower_stability + ci_upper_stability

        return mean_stability < self.convergence_threshold and ci_range_stability < self.convergence_threshold

    def test_convergence(self, metric_fn, features):
        if isinstance(features, torch.Tensor):
            features = features.cpu().numpy()

        if features.shape[0] == 0:
            print("Warning: Empty features tensor for LiDAR calculation")
            return {
                'final_value': 0.0, 'convergence': [], 'bootstrap_statistics': [],
                'grid_results': {}, 'mean': 0.0, 'std': 0.0, 'ci_lower': None,
                'ci_upper': None, 'converged': False, 'converged_at': (0, 0), 'final_config': (0, 0)
            }

        n_total_images, max_augs_per_image, feature_dim = features.shape

        if self.max_images is not None:
            n_total_images = min(n_total_images, self.max_images)
        if self.max_augs_per_image is not None:
            max_augs_per_image = min(max_augs_per_image, self.max_augs_per_image)

        image_steps = range(self.step_size_images, n_total_images + 1, self.step_size_images)
        image_steps = list(image_steps) if image_steps else [min(n_total_images, self.step_size_images)]

        aug_steps = range(self.step_size_augs, max_augs_per_image + 1, self.step_size_augs)
        aug_steps = list(aug_steps) if aug_steps else [min(max_augs_per_image, self.step_size_augs)]

        total_steps = len(image_steps) * len(aug_steps)
        progress_bar = tqdm(total=total_steps, desc=f"Testing convergence for LiDAR")

        grid_results = {}
        for n_images in image_steps:
            grid_results[n_images] = {}

            for n_augs in aug_steps:
                if n_images <= features.shape[0]:
                    subset = features[:n_images, :n_augs, :]
                    direct_value = metric_fn(subset)
                else:
                    direct_value = 0.0

                bootstrap_stats = self._run_bootstrap(
                    metric_fn, features, n_images, n_augs, self.bootstrap_samples
                )

                self.convergence_results.append((n_images, n_augs, direct_value))
                self.bootstrap_statistics.append(bootstrap_stats)
                grid_results[n_images][n_augs] = bootstrap_stats['mean']

                progress_bar.update(1)

                if n_augs == aug_steps[-1] and self._check_convergence():
                    self.is_converged = True
                    self.converged_at = (n_images, n_augs)
                    print(f"LiDAR converged at {n_images} images with {n_augs} augs per image")
                    print(f"  Final bootstrap value: {bootstrap_stats['mean']:.4f}, {self.confidence_level*100:.0f}% CI: "
                          f"[{bootstrap_stats['ci_lower']:.4f}, {bootstrap_stats['ci_upper']:.4f}]")
                    break

            if self.is_converged:
                break

        progress_bar.close()

        final_stats = self.bootstrap_statistics[-1] if self.bootstrap_statistics else {
            'mean': 0.0, 'std': 0.0, 'ci_lower': None, 'ci_upper': None
        }
        final_config = self.convergence_results[-1][:2] if self.convergence_results else (0, 0)

        return {
            'final_value': final_stats['mean'],
            'direct_final_value': self.convergence_results[-1][2] if self.convergence_results else 0.0,
            'convergence': self.convergence_results,
            'bootstrap_statistics': [{
                'images': self.convergence_results[i][0],
                'augs': self.convergence_results[i][1],
                'mean': stats['mean'], 'std': stats['std'],
                'ci_lower': stats['ci_lower'], 'ci_upper': stats['ci_upper'],
                'values': stats['values'].tolist()
            } for i, stats in enumerate(self.bootstrap_statistics)],
            'grid_results': grid_results,
            'mean': final_stats['mean'], 'std': final_stats['std'],
            'ci_lower': final_stats['ci_lower'], 'ci_upper': final_stats['ci_upper'],
            'converged': self.is_converged,
            'converged_at': self.converged_at if self.is_converged else final_config,
            'final_config': final_config
        }


def calculate_combined_task_agnostic_metrics(
    all_features,
    all_aug_features,
    output_dir,
    start_size=10000,
    step_size=1000,
    convergence_threshold=1e-3,
    convergence_min_steps=5,
    confidence_level=0.95,
    bootstrap_samples=100,
    max_features=50000,
    lidar_step_size_images=10,
    lidar_step_size_augs=5,
    metrics_file=None
):
    """
    Calculate all task-agnostic metrics using combined features from all datasets,
    with improved bootstrap-based convergence testing.
    """
    # Create metrics directory if it doesn't exist
    ta_metrics_dir = os.path.join(output_dir, "task_agnostic_metrics")
    os.makedirs(ta_metrics_dir, exist_ok=True)

    # Initialize final metrics structure
    metrics = {}

    # Check if complete metrics file already exists
    if metrics_file and os.path.exists(metrics_file):
        print(f"Task-agnostic metrics already exist at {metrics_file}, loading...")
        with open(metrics_file, 'r') as f:
            return json.load(f)

    print("Calculating combined task-agnostic metrics from all datasets...")

    # Combine features for standard metrics
    combined_features = []
    for dataset, features in all_features.items():
        if isinstance(features, torch.Tensor):
            combined_features.append(features)
        elif isinstance(features, dict) and 'features' in features:
            combined_features.append(features['features'])
        else:
            print(f"Warning: Could not process features from {dataset}")

    if combined_features:
        combined_features = torch.cat(combined_features, dim=0)
        print(f"Combined features shape: {combined_features.shape}")
    else:
        combined_features = torch.zeros((0, 1024))
        print("Warning: No valid features found")

    # 1. Check for existing RankMe metric and calculate if needed
    rankme_file = os.path.join(ta_metrics_dir, "rankme_metric.json")
    if os.path.exists(rankme_file):
        print(f"Loading existing RankMe metric from {rankme_file}")
        with open(rankme_file, 'r') as f:
            rankme_results = json.load(f)
    else:
        # Calculate RankMe with convergence testing
        print("Calculating RankMe metric...")
        try:
            def rankme_wrapper(x):
                return calculate_rankme_metric(x).item()

            rankme_tester = AdvancedConvergenceTesting(
                metric_name="RankMe",
                start_size=start_size,
                step_size=step_size,
                min_steps=convergence_min_steps,
                convergence_threshold=convergence_threshold,
                confidence_level=confidence_level,
                bootstrap_samples=bootstrap_samples,
                max_features=max_features
            )

            rankme_results = rankme_tester.test_convergence(rankme_wrapper, combined_features)

            # Save RankMe results immediately
            with open(rankme_file, 'w') as f:
                json.dump(rankme_results, f, indent=2)
            print(f"RankMe metric saved to {rankme_file}")

            # Visualize RankMe convergence
            plt.figure(figsize=(10, 6))
            x = [entry['size'] for entry in rankme_results['bootstrap_statistics']]
            y = [entry['mean'] for entry in rankme_results['bootstrap_statistics']]
            plt.plot(x, y, 'o-', label='RankMe Value (Bootstrap Mean)')

            # Add confidence intervals from bootstrap statistics
            ci_lower = [entry['ci_lower'] for entry in rankme_results['bootstrap_statistics']]
            ci_upper = [entry['ci_upper'] for entry in rankme_results['bootstrap_statistics']]

            if all(x is not None for x in ci_lower) and all(x is not None for x in ci_upper):
                plt.fill_between(x, ci_lower, ci_upper, alpha=0.2, label=f'{confidence_level*100:.0f}% Confidence Interval')

            plt.xlabel('Number of Features')
            plt.ylabel('RankMe Value')
            plt.title('RankMe Convergence Testing')
            if rankme_results['converged']:
                plt.axvline(x=rankme_results['converged_at_size'], color='r', linestyle='--',
                            label=f'Converged at {rankme_results["converged_at_size"]} features')
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(ta_metrics_dir, 'rankme_convergence.png'), dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"Error calculating RankMe: {e}")
            rankme_results = {"error": str(e), "mean": 0.0, "std": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "converged": False}

        # Clear memory after RankMe calculation
        gc.collect()
        torch.cuda.empty_cache()

    # Add to final metrics
    metrics['rankme'] = rankme_results

    # 2. Check for existing CLID metric and calculate if needed
    clid_file = os.path.join(ta_metrics_dir, "clid_metric.json")
    if os.path.exists(clid_file):
        print(f"Loading existing CLID metric from {clid_file}")
        with open(clid_file, 'r') as f:
            clid_results = json.load(f)
    else:
        # Calculate CLID with convergence testing
        print("Calculating CLID metric...")
        try:
            def clid_wrapper(x):
                # This wrapper returns a single combined CLID value
                return calculate_clid_metric(x)

            clid_tester = AdvancedConvergenceTesting(
                metric_name="CLID",
                start_size=start_size,
                step_size=step_size,
                min_steps=convergence_min_steps,
                convergence_threshold=convergence_threshold,
                confidence_level=confidence_level,
                bootstrap_samples=bootstrap_samples,
                max_features=max_features
            )

            clid_results = clid_tester.test_convergence(clid_wrapper, combined_features)

            # Save CLID results immediately
            with open(clid_file, 'w') as f:
                json.dump(clid_results, f, indent=2)
            print(f"CLID metric saved to {clid_file}")

            # Visualize CLID convergence
            plt.figure(figsize=(10, 6))
            x = [entry['size'] for entry in clid_results['bootstrap_statistics']]
            y = [entry['mean'] for entry in clid_results['bootstrap_statistics']]
            plt.plot(x, y, 'o-', label='CLID Value (Bootstrap Mean)')

            # Add confidence intervals from bootstrap statistics
            ci_lower = [entry['ci_lower'] for entry in clid_results['bootstrap_statistics']]
            ci_upper = [entry['ci_upper'] for entry in clid_results['bootstrap_statistics']]

            if all(x is not None for x in ci_lower) and all(x is not None for x in ci_upper):
                plt.fill_between(x, ci_lower, ci_upper, alpha=0.2, label=f'{confidence_level*100:.0f}% Confidence Interval')

            plt.xlabel('Number of Features')
            plt.ylabel('CLID Value')
            plt.title('CLID Convergence Testing')
            if clid_results['converged']:
                plt.axvline(x=clid_results['converged_at_size'], color='r', linestyle='--',
                            label=f'Converged at {clid_results["converged_at_size"]} features')
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(ta_metrics_dir, 'clid_convergence.png'), dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"Error calculating CLID: {e}")
            clid_results = {"error": str(e), "mean": 0.0, "std": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "converged": False}

        # Clear memory after CLID calculation
        gc.collect()
        torch.cuda.empty_cache()

    # Add to final metrics
    metrics['clid'] = clid_results

    # 3. Check for existing Alpha-ReQ metric and calculate if needed
    alphareq_file = os.path.join(ta_metrics_dir, "alphareq_metric.json")
    if os.path.exists(alphareq_file):
        print(f"Loading existing Alpha-ReQ metric from {alphareq_file}")
        with open(alphareq_file, 'r') as f:
            alphareq_results = json.load(f)
    else:
        # Calculate Alpha-ReQ with convergence testing
        print("Calculating Alpha-ReQ metric...")
        try:
            def alphareq_wrapper(x):
                results = calculate_alphareq_metric(x)
                return results['alpha']  # Return only alpha for convergence testing

            alphareq_tester = AdvancedConvergenceTesting(
                metric_name="Alpha-ReQ",
                start_size=start_size,
                step_size=step_size,
                min_steps=convergence_min_steps,
                convergence_threshold=convergence_threshold,
                confidence_level=confidence_level,
                bootstrap_samples=bootstrap_samples,
                max_features=max_features
            )

            alphareq_results = alphareq_tester.test_convergence(alphareq_wrapper, combined_features)

            # Calculate final full Alpha-ReQ values on converged sample size
            final_sample_size = alphareq_results['final_sample_size']
            final_results = calculate_alphareq_metric(combined_features[:final_sample_size])

            # Merge additional alpha-req metrics with convergence results
            for key, value in final_results.items():
                if key != 'alpha':  # Skip alpha as it's already in alphareq_results
                    alphareq_results[key] = value

            # Save Alpha-ReQ results immediately
            with open(alphareq_file, 'w') as f:
                json.dump(alphareq_results, f, indent=2)
            print(f"Alpha-ReQ metric saved to {alphareq_file}")

            # Visualize Alpha-ReQ convergence
            plt.figure(figsize=(10, 6))
            x = [entry['size'] for entry in alphareq_results['bootstrap_statistics']]
            y = [entry['mean'] for entry in alphareq_results['bootstrap_statistics']]
            plt.plot(x, y, 'o-', label='Alpha Value (Bootstrap Mean)')

            # Add confidence intervals from bootstrap statistics
            ci_lower = [entry['ci_lower'] for entry in alphareq_results['bootstrap_statistics']]
            ci_upper = [entry['ci_upper'] for entry in alphareq_results['bootstrap_statistics']]

            if all(x is not None for x in ci_lower) and all(x is not None for x in ci_upper):
                plt.fill_between(x, ci_lower, ci_upper, alpha=0.2, label=f'{confidence_level*100:.0f}% Confidence Interval')

            plt.xlabel('Number of Features')
            plt.ylabel('Alpha Value')
            plt.title('Alpha-ReQ Convergence Testing')
            if alphareq_results['converged']:
                plt.axvline(x=alphareq_results['converged_at_size'], color='r', linestyle='--',
                            label=f'Converged at {alphareq_results["converged_at_size"]} features')
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(ta_metrics_dir, 'alphareq_convergence.png'), dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"Error calculating Alpha-ReQ: {e}")
            alphareq_results = {"error": str(e), "mean": 0.0, "std": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "converged": False, "r_squared": 0.0}

        # Clear memory after Alpha-ReQ calculation
        gc.collect()
        torch.cuda.empty_cache()

    # Add to final metrics
    metrics['alphareq'] = alphareq_results

    # We no longer need combined_features - clear it to free memory
    del combined_features
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Check for existing LiDAR metric and calculate if needed
    lidar_file = os.path.join(ta_metrics_dir, "lidar_metric.json")
    if os.path.exists(lidar_file):
        print(f"Loading existing LiDAR metric from {lidar_file}")
        with open(lidar_file, 'r') as f:
            lidar_results = json.load(f)
    else:
        # Calculate LiDAR with advanced convergence testing
        print("Calculating LiDAR metric...")
        try:
            # UPDATED: Combine augmentation features for LiDAR
            # Now handling the new format where each feature is a tensor of shape [n_samples, n_augmentations, feature_dim]
            combined_aug_features = []
            for dataset, aug_features in all_aug_features.items():
                # Now aug_features should be a tensor of shape [n_samples, n_augmentations, feature_dim]
                if isinstance(aug_features, torch.Tensor) and aug_features.dim() == 3:
                    combined_aug_features.append(aug_features)

            # Concatenate all features along the first dimension (n_samples)
            if combined_aug_features:
                combined_aug_features = torch.cat(combined_aug_features, dim=0)
            else:
                # Create empty tensor with correct shape if no features
                combined_aug_features = torch.zeros((0, 10, 1024), device='cpu')

            print(f"Combined features shape for LiDAR: {combined_aug_features.shape}")

            # Limit the number of images if needed to avoid memory issues
            max_images = min(500, combined_aug_features.shape[0])
            if max_images < combined_aug_features.shape[0]:
                print(f"Limiting to {max_images} images for LiDAR calculation to avoid memory issues")
                combined_aug_features = combined_aug_features[:max_images]

            # Free up some memory
            gc.collect()
            torch.cuda.empty_cache()

            # Use the new convergence testing class with try-except for safety
            lidar_tester = AdvancedLiDARConvergenceTesting(
                step_size_images=lidar_step_size_images,
                step_size_augs=lidar_step_size_augs,
                min_steps=convergence_min_steps,
                convergence_threshold=convergence_threshold,
                confidence_level=confidence_level,
                bootstrap_samples=bootstrap_samples,
                max_images=max_images,  # Add this to limit maximum images
                max_augs_per_image=min(20, combined_aug_features.shape[1])  # Limit augmentations too
            )

            lidar_results = lidar_tester.test_convergence(calculate_lidar_metric, combined_aug_features)

            # Convert all keys in grid_results to strings to ensure serialization works properly
            if 'grid_results' in lidar_results:
                string_grid_results = {}
                for img_key, img_dict in lidar_results['grid_results'].items():
                    # Ensure img_key is string
                    str_img_key = str(img_key)
                    string_grid_results[str_img_key] = {}

                    for aug_key, value in img_dict.items():
                        # Ensure aug_key is string
                        str_aug_key = str(aug_key)
                        string_grid_results[str_img_key][str_aug_key] = value

                lidar_results['grid_results'] = string_grid_results

            # Ensure final_config is properly stored as list, not tuple
            if 'final_config' in lidar_results and isinstance(lidar_results['final_config'], tuple):
                lidar_results['final_config'] = list(lidar_results['final_config'])

            if 'converged_at' in lidar_results and isinstance(lidar_results['converged_at'], tuple):
                lidar_results['converged_at'] = list(lidar_results['converged_at'])

            # Save LiDAR results immediately
            with open(lidar_file, 'w') as f:
                json.dump(lidar_results, f, indent=2)
            print(f"LiDAR metric saved to {lidar_file}")

            # Visualize LiDAR convergence grid - FIX: Convert keys properly
            if 'grid_results' in lidar_results:
                grid_results = lidar_results['grid_results']

                # Create grid for heatmap using string keys
                image_steps = sorted([int(k) for k in grid_results.keys()])

                if image_steps:
                    # Ensure we have the first key as string
                    first_key = str(image_steps[0])
                    if first_key in grid_results:
                        aug_steps = sorted([int(k) for k in grid_results[first_key].keys()])

                        if aug_steps:
                            lidar_grid = np.zeros((len(image_steps), len(aug_steps)))

                            for i, n_images in enumerate(image_steps):
                                img_key = str(n_images)
                                if img_key in grid_results:
                                    for j, n_augs in enumerate(aug_steps):
                                        aug_key = str(n_augs)
                                        if aug_key in grid_results[img_key]:
                                            lidar_grid[i, j] = grid_results[img_key][aug_key]

                            plt.figure(figsize=(10, 8))
                            plt.imshow(lidar_grid, interpolation='nearest', aspect='auto')
                            plt.colorbar(label='LiDAR Value')
                            plt.xticks(range(len(aug_steps)), aug_steps)
                            plt.yticks(range(len(image_steps)), image_steps)
                            plt.xlabel('Number of Augmentations per Image')
                            plt.ylabel('Number of Images')
                            plt.title('LiDAR Convergence Testing Grid')

                            if lidar_results['converged']:
                                # Find the indices of the convergence point
                                conv_img, conv_aug = lidar_results['converged_at']
                                try:
                                    img_idx = image_steps.index(conv_img)
                                    aug_idx = aug_steps.index(conv_aug)
                                    plt.plot(aug_idx, img_idx, 'rx', markersize=12,
                                            label=f'Converged at ({conv_img} images, {conv_aug} augs)')
                                    plt.legend()
                                except (ValueError, TypeError) as e:
                                    print(f"Error plotting convergence point: {e}")

                            plt.tight_layout()
                            plt.savefig(os.path.join(ta_metrics_dir, 'lidar_convergence_grid.png'), dpi=300, bbox_inches='tight')
                            plt.close()

        except Exception as e:
            print(f"Error calculating LiDAR: {e}")
            import traceback
            traceback.print_exc()
            lidar_results = {
                "error": str(e),
                "mean": 0.0,
                "std": 0.0,
                "ci_lower": 0.0,
                "ci_upper": 0.0,
                "converged": False,
                "final_config": [0, 0],
                "final_value": 0.0
            }

        # Clear memory after LiDAR calculation
        if 'combined_aug_features' in locals():
            del combined_aug_features
        gc.collect()
        torch.cuda.empty_cache()

    # Add to final metrics
    metrics['lidar'] = lidar_results

    # Save full combined metrics
    if metrics_file is not None:
        os.makedirs(os.path.dirname(metrics_file), exist_ok=True)

        # Create a serializable version of the metrics
        serializable_metrics = {}
        for metric_name, metric_data in metrics.items():
            serializable_metrics[metric_name] = {}
            for key, value in metric_data.items():
                if isinstance(value, np.ndarray):
                    serializable_metrics[metric_name][key] = value.tolist()
                elif isinstance(value, list) and any(isinstance(x, tuple) for x in value):
                    # Handle lists of tuples by converting to list of lists
                    serializable_metrics[metric_name][key] = [list(x) if isinstance(x, tuple) else x for x in value]
                elif isinstance(value, tuple):
                    serializable_metrics[metric_name][key] = list(value)
                elif isinstance(value, dict) and any(isinstance(x, torch.Tensor) for x in value.values()):
                    # Handle dictionaries with tensor values
                    serializable_dict = {}
                    for k, v in value.items():
                        if isinstance(v, torch.Tensor):
                            serializable_dict[k] = v.tolist()
                        else:
                            serializable_dict[k] = v
                    serializable_metrics[metric_name][key] = serializable_dict
                else:
                    serializable_metrics[metric_name][key] = value

        with open(metrics_file, 'w') as f:
            json.dump(serializable_metrics, f, indent=2)

    # Create a summary table with final values - now using bootstrap means consistently
    summary = {
        'RankMe': {
            'Value': rankme_results['mean'],
            'Converged': rankme_results['converged'],
            'Features Used': rankme_results.get('final_sample_size', 0),
        },
        'CLID': {
            'Value': clid_results['mean'],
            'Converged': clid_results['converged'],
            'Features Used': clid_results.get('final_sample_size', 0),
        },
        'Alpha-ReQ': {
            'Alpha': alphareq_results['mean'],
            'R²': alphareq_results.get('r_squared', 0.0),
            'Converged': alphareq_results['converged'],
            'Features Used': alphareq_results.get('final_sample_size', 0),
        },
        'LiDAR': {
            'Value': lidar_results.get('mean', 0.0),  # Use get() to avoid KeyError
            'Converged': lidar_results.get('converged', False),
            'Images Used': lidar_results.get('final_config', [0, 0])[0] if isinstance(lidar_results.get('final_config', [0, 0]), list) else 0,
            'Augmentations per Type': lidar_results.get('final_config', [0, 0])[1] if isinstance(lidar_results.get('final_config', [0, 0]), list) else 0,
        }
    }

    # Safeguard all values in summary to ensure they're serializable
    for metric_name, metric_data in summary.items():
        for key, value in metric_data.items():
            if isinstance(value, (np.integer, np.floating)):
                summary[metric_name][key] = float(value)

    # Save summary
    summary_path = os.path.join(ta_metrics_dir, "summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    # Print summary
    print("\nTask-Agnostic Metrics Summary:")
    print("------------------------------")
    print(f"RankMe: {summary['RankMe']['Value']:.4f} (Converged: {summary['RankMe']['Converged']})")
    print(f"CLID: {summary['CLID']['Value']:.4f} (Converged: {summary['CLID']['Converged']})")
    print(f"Alpha-ReQ: {summary['Alpha-ReQ']['Alpha']:.4f} (R²: {summary['Alpha-ReQ']['R²']:.4f}, Converged: {summary['Alpha-ReQ']['Converged']})")
    print(f"LiDAR: {summary['LiDAR']['Value']:.4f} (Converged: {summary['LiDAR']['Converged']})")
    print("------------------------------")

    return metrics
