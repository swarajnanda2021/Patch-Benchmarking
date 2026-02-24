import os
import json
import numpy as np
import matplotlib.pyplot as plt


def create_summary_tables(output_dir):
    """
    Create summary tables for all metrics across checkpoints.
    """
    summaries_dir = os.path.join(output_dir, "summaries")
    os.makedirs(summaries_dir, exist_ok=True)

    checkpoint_dirs = []
    for d in os.listdir(output_dir):
        if d.startswith('iteration_') and os.path.isdir(os.path.join(output_dir, d)):
            checkpoint_dirs.append(d)

    if not checkpoint_dirs:
        print("No checkpoint directories found for summaries")
        return

    iterations = []
    for checkpoint_dir in checkpoint_dirs:
        if checkpoint_dir == 'iteration_final':
            iterations.append(('final', float('inf'), checkpoint_dir))
        else:
            try:
                iter_num = int(checkpoint_dir.split('_')[1])
                iterations.append((checkpoint_dir.split('_')[1], iter_num, checkpoint_dir))
            except:
                continue

    sorted_iterations = [it[2] for it in sorted(iterations, key=lambda x: x[1])]

    all_metrics = {}
    for iteration in sorted_iterations:
        metrics_file = os.path.join(output_dir, iteration, "all_metrics.json")
        if os.path.exists(metrics_file):
            with open(metrics_file, 'r') as f:
                all_metrics[iteration] = json.load(f)

    if not all_metrics:
        print("No metrics found for summaries")
        return

    classification_datasets = set()
    segmentation_datasets = set()

    for metrics in all_metrics.values():
        for dataset in metrics:
            if dataset != 'task_agnostic':
                if 'monte_carlo' in metrics[dataset]:
                    classification_datasets.add(dataset)
                if 'segmentation' in metrics[dataset]:
                    segmentation_datasets.add(dataset)

    # Create classification summary
    classification_summary = {
        'iterations': sorted_iterations,
        'datasets': {}
    }

    for dataset in classification_datasets:
        classification_summary['datasets'][dataset] = {
            'monte_carlo_accuracy': [],
            'monte_carlo_accuracy_ci': [],
            'monte_carlo_auc': [],
            'monte_carlo_auc_ci': [],
            'monte_carlo_f1': [],
            'monte_carlo_f1_ci': []
        }

        for iteration in sorted_iterations:
            if iteration in all_metrics and dataset in all_metrics[iteration]:
                metrics = all_metrics[iteration][dataset]

                if 'monte_carlo' in metrics:
                    mc_metrics = metrics['monte_carlo']

                    if 'accuracy' in mc_metrics and 'mean' in mc_metrics['accuracy']:
                        classification_summary['datasets'][dataset]['monte_carlo_accuracy'].append(
                            mc_metrics['accuracy']['mean']
                        )
                        if 'ci_95' in mc_metrics['accuracy']:
                            classification_summary['datasets'][dataset]['monte_carlo_accuracy_ci'].append(
                                mc_metrics['accuracy']['ci_95']
                            )
                        else:
                            classification_summary['datasets'][dataset]['monte_carlo_accuracy_ci'].append(None)
                    else:
                        classification_summary['datasets'][dataset]['monte_carlo_accuracy'].append(None)
                        classification_summary['datasets'][dataset]['monte_carlo_accuracy_ci'].append(None)

                    if 'auc' in mc_metrics and 'mean' in mc_metrics['auc'] and mc_metrics['auc']['mean'] is not None:
                        classification_summary['datasets'][dataset]['monte_carlo_auc'].append(
                            mc_metrics['auc']['mean']
                        )
                        if 'ci_95' in mc_metrics['auc'] and mc_metrics['auc']['ci_95'] is not None:
                            classification_summary['datasets'][dataset]['monte_carlo_auc_ci'].append(
                                mc_metrics['auc']['ci_95']
                            )
                        else:
                            classification_summary['datasets'][dataset]['monte_carlo_auc_ci'].append(None)
                    else:
                        classification_summary['datasets'][dataset]['monte_carlo_auc'].append(None)
                        classification_summary['datasets'][dataset]['monte_carlo_auc_ci'].append(None)

                    if 'f1' in mc_metrics and 'mean' in mc_metrics['f1'] and mc_metrics['f1']['mean'] is not None:
                        classification_summary['datasets'][dataset]['monte_carlo_f1'].append(
                            mc_metrics['f1']['mean']
                        )
                        if 'ci_95' in mc_metrics['f1'] and mc_metrics['f1']['ci_95'] is not None:
                            classification_summary['datasets'][dataset]['monte_carlo_f1_ci'].append(
                                mc_metrics['f1']['ci_95']
                            )
                        else:
                            classification_summary['datasets'][dataset]['monte_carlo_f1_ci'].append(None)
                    else:
                        classification_summary['datasets'][dataset]['monte_carlo_f1'].append(None)
                        classification_summary['datasets'][dataset]['monte_carlo_f1_ci'].append(None)
                else:
                    for key in ['monte_carlo_accuracy', 'monte_carlo_accuracy_ci', 'monte_carlo_auc',
                               'monte_carlo_auc_ci', 'monte_carlo_f1', 'monte_carlo_f1_ci']:
                        classification_summary['datasets'][dataset][key].append(None)
            else:
                for key in ['monte_carlo_accuracy', 'monte_carlo_accuracy_ci', 'monte_carlo_auc',
                           'monte_carlo_auc_ci', 'monte_carlo_f1', 'monte_carlo_f1_ci']:
                    classification_summary['datasets'][dataset][key].append(None)

    if classification_datasets:
        classification_summary_path = os.path.join(summaries_dir, "classification_summary.json")
        with open(classification_summary_path, 'w') as f:
            json.dump(classification_summary, f, indent=2)

        for dataset in classification_datasets:
            # Accuracy plot
            plt.figure(figsize=(10, 6))
            y = classification_summary['datasets'][dataset]['monte_carlo_accuracy']
            x = list(range(len(y)))

            valid_indices = [i for i, val in enumerate(y) if val is not None]

            if valid_indices:
                valid_x = [x[i] for i in valid_indices]
                valid_y = [y[i] for i in valid_indices]
                ci_values = classification_summary['datasets'][dataset]['monte_carlo_accuracy_ci']
                valid_ci = [ci_values[i] for i in valid_indices if ci_values[i] is not None]
                valid_ci_x = [valid_x[i] for i, _ in enumerate(valid_ci) if valid_ci[i] is not None]

                if valid_ci:
                    lower_err = [y - ci[0] for y, ci in zip([valid_y[i] for i, _ in enumerate(valid_ci) if valid_ci[i] is not None], valid_ci)]
                    upper_err = [ci[1] - y for y, ci in zip([valid_y[i] for i, _ in enumerate(valid_ci) if valid_ci[i] is not None], valid_ci)]
                    asymmetric_err = [lower_err, upper_err]
                    plt.errorbar(valid_ci_x, [valid_y[i] for i, _ in enumerate(valid_ci) if valid_ci[i] is not None],
                                yerr=asymmetric_err, fmt='o-', capsize=5, label=f'{dataset} Accuracy with 95% CI')
                else:
                    plt.plot(valid_x, valid_y, 'o-', label=f'{dataset} Accuracy')

            plt.xlabel('Checkpoint')
            plt.ylabel('Accuracy')
            plt.title(f'{dataset} Accuracy vs. Checkpoint')
            plt.xticks(x, [it.replace('iteration_', '') for it in sorted_iterations], rotation=45)
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(summaries_dir, f"{dataset}_accuracy.png"), dpi=300, bbox_inches='tight')
            plt.close()

            # AUC plot
            plt.figure(figsize=(10, 6))
            y = classification_summary['datasets'][dataset]['monte_carlo_auc']
            valid_indices = [i for i, val in enumerate(y) if val is not None]

            if valid_indices:
                valid_x = [x[i] for i in valid_indices]
                valid_y = [y[i] for i in valid_indices]
                ci_values = classification_summary['datasets'][dataset]['monte_carlo_auc_ci']
                valid_ci = [ci_values[i] for i in valid_indices if ci_values[i] is not None]
                valid_ci_x = [valid_x[i] for i, ci in enumerate(valid_ci) if ci is not None]

                if valid_ci:
                    lower_err = [y - ci[0] for y, ci in zip([valid_y[i] for i, _ in enumerate(valid_ci) if valid_ci[i] is not None], valid_ci)]
                    upper_err = [ci[1] - y for y, ci in zip([valid_y[i] for i, _ in enumerate(valid_ci) if valid_ci[i] is not None], valid_ci)]
                    asymmetric_err = [lower_err, upper_err]
                    plt.errorbar(valid_ci_x, [valid_y[i] for i, _ in enumerate(valid_ci) if valid_ci[i] is not None],
                                yerr=asymmetric_err, fmt='o-', capsize=5, label=f'{dataset} AUC with 95% CI')
                else:
                    plt.plot(valid_x, valid_y, 'o-', label=f'{dataset} AUC')

            plt.xlabel('Checkpoint')
            plt.ylabel('AUC')
            plt.title(f'{dataset} AUC vs. Checkpoint')
            plt.xticks(x, [it.replace('iteration_', '') for it in sorted_iterations], rotation=45)
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(summaries_dir, f"{dataset}_auc.png"), dpi=300, bbox_inches='tight')
            plt.close()

            # F1 plot
            plt.figure(figsize=(10, 6))
            y = classification_summary['datasets'][dataset]['monte_carlo_f1']
            valid_indices = [i for i, val in enumerate(y) if val is not None]

            if valid_indices:
                valid_x = [x[i] for i in valid_indices]
                valid_y = [y[i] for i in valid_indices]
                ci_values = classification_summary['datasets'][dataset]['monte_carlo_f1_ci']
                valid_ci = [ci_values[i] for i in valid_indices if ci_values[i] is not None]
                valid_ci_x = [valid_x[i] for i, ci in enumerate(valid_ci) if ci is not None]

                if valid_ci:
                    lower_err = [y - ci[0] for y, ci in zip([valid_y[i] for i, _ in enumerate(valid_ci) if valid_ci[i] is not None], valid_ci)]
                    upper_err = [ci[1] - y for y, ci in zip([valid_y[i] for i, _ in enumerate(valid_ci) if valid_ci[i] is not None], valid_ci)]
                    asymmetric_err = [lower_err, upper_err]
                    plt.errorbar(valid_ci_x, [valid_y[i] for i, _ in enumerate(valid_ci) if valid_ci[i] is not None],
                                yerr=asymmetric_err, fmt='o-', capsize=5, label=f'{dataset} F1 with 95% CI')
                else:
                    plt.plot(valid_x, valid_y, 'o-', label=f'{dataset} F1 Score')

            plt.xlabel('Checkpoint')
            plt.ylabel('F1 Score')
            plt.title(f'{dataset} F1 Score vs. Checkpoint')
            plt.xticks(x, [it.replace('iteration_', '') for it in sorted_iterations], rotation=45)
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(summaries_dir, f"{dataset}_f1.png"), dpi=300, bbox_inches='tight')
            plt.close()

    # Create segmentation summary
    segmentation_summary = {
        'iterations': sorted_iterations,
        'datasets': {}
    }

    for dataset in segmentation_datasets:
        segmentation_summary['datasets'][dataset] = {
            'metric_mean': [], 'metric_std': [], 'metric_ci': [], 'metric_type': None
        }

        for iteration in sorted_iterations:
            if iteration in all_metrics and dataset in all_metrics[iteration] and 'segmentation' in all_metrics[iteration][dataset]:
                seg_metrics = all_metrics[iteration][dataset]['segmentation']

                if 'pq_mean' in seg_metrics:
                    if segmentation_summary['datasets'][dataset]['metric_type'] is None:
                        segmentation_summary['datasets'][dataset]['metric_type'] = 'pq'
                    segmentation_summary['datasets'][dataset]['metric_mean'].append(seg_metrics.get('pq_mean', None))
                    segmentation_summary['datasets'][dataset]['metric_std'].append(seg_metrics.get('pq_std', None))
                    if 'pq_ci_lower' in seg_metrics and 'pq_ci_upper' in seg_metrics:
                        segmentation_summary['datasets'][dataset]['metric_ci'].append(
                            [seg_metrics['pq_ci_lower'], seg_metrics['pq_ci_upper']]
                        )
                    else:
                        segmentation_summary['datasets'][dataset]['metric_ci'].append(None)
                elif 'aji_mean' in seg_metrics:
                    if segmentation_summary['datasets'][dataset]['metric_type'] is None:
                        segmentation_summary['datasets'][dataset]['metric_type'] = 'aji'
                    segmentation_summary['datasets'][dataset]['metric_mean'].append(seg_metrics.get('aji_mean', None))
                    segmentation_summary['datasets'][dataset]['metric_std'].append(seg_metrics.get('aji_std', None))
                    if 'aji_ci_lower' in seg_metrics and 'aji_ci_upper' in seg_metrics:
                        segmentation_summary['datasets'][dataset]['metric_ci'].append(
                            [seg_metrics['aji_ci_lower'], seg_metrics['aji_ci_upper']]
                        )
                    else:
                        segmentation_summary['datasets'][dataset]['metric_ci'].append(None)
                else:
                    segmentation_summary['datasets'][dataset]['metric_mean'].append(None)
                    segmentation_summary['datasets'][dataset]['metric_std'].append(None)
                    segmentation_summary['datasets'][dataset]['metric_ci'].append(None)
            else:
                segmentation_summary['datasets'][dataset]['metric_mean'].append(None)
                segmentation_summary['datasets'][dataset]['metric_std'].append(None)
                segmentation_summary['datasets'][dataset]['metric_ci'].append(None)

    if segmentation_datasets:
        segmentation_summary_path = os.path.join(summaries_dir, "segmentation_summary.json")
        with open(segmentation_summary_path, 'w') as f:
            json.dump(segmentation_summary, f, indent=2)

        for dataset in segmentation_datasets:
            metric_type = segmentation_summary['datasets'][dataset]['metric_type']
            metric_label = 'PQ' if metric_type == 'pq' else 'AJI'

            plt.figure(figsize=(10, 6))
            y = segmentation_summary['datasets'][dataset]['metric_mean']
            yerr = segmentation_summary['datasets'][dataset]['metric_std']
            ci_values = segmentation_summary['datasets'][dataset]['metric_ci']
            x = list(range(len(y)))

            valid_indices = [i for i, val in enumerate(y) if val is not None]

            if valid_indices:
                valid_x = [x[i] for i in valid_indices]
                valid_y = [y[i] for i in valid_indices]

                if any(ci is not None for ci in ci_values):
                    valid_ci = [ci_values[i] for i in valid_indices if ci_values[i] is not None]
                    valid_ci_x = [valid_x[i] for i, ci in enumerate(valid_ci) if ci is not None]

                    if valid_ci:
                        lower_err = [y - ci[0] for y, ci in zip([valid_y[i] for i, _ in enumerate(valid_ci) if valid_ci[i] is not None], valid_ci)]
                        upper_err = [ci[1] - y for y, ci in zip([valid_y[i] for i, _ in enumerate(valid_ci) if valid_ci[i] is not None], valid_ci)]
                        asymmetric_err = [lower_err, upper_err]
                        plt.errorbar(valid_ci_x, [valid_y[i] for i, _ in enumerate(valid_ci) if valid_ci[i] is not None],
                                    yerr=asymmetric_err, fmt='o-', capsize=5, label=f'{dataset} {metric_label} with 95% CI')
                else:
                    valid_yerr = [yerr[i] for i in valid_indices if yerr[i] is not None]
                    valid_err_x = [valid_x[i] for i, err in enumerate(valid_yerr) if err is not None]

                    if valid_yerr:
                        plt.errorbar(valid_err_x, [valid_y[i] for i, _ in enumerate(valid_yerr) if valid_yerr[i] is not None],
                                    yerr=valid_yerr, fmt='o-', capsize=5, label=f'{dataset} {metric_label} with Std Dev')

                plt.plot(valid_x, valid_y, 'o-', label=f'{dataset} {metric_label} Mean' if not (any(ci is not None for ci in ci_values) or any(err is not None for err in yerr)) else None)

            plt.xlabel('Checkpoint')
            plt.ylabel(f'{metric_label} (Mean)')
            plt.title(f'{dataset} {metric_label} vs. Checkpoint')
            plt.xticks(x, [it.replace('iteration_', '') for it in sorted_iterations], rotation=45)
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(summaries_dir, f"{dataset}_{metric_type}.png"), dpi=300, bbox_inches='tight')
            plt.close()

    # Check if task-agnostic metrics exist before creating summary
    has_task_agnostic = any('task_agnostic' in all_metrics.get(it, {}) and all_metrics[it]['task_agnostic']
                            for it in sorted_iterations)

    if has_task_agnostic:
        task_agnostic_summary = {
            'iterations': sorted_iterations,
            'metrics': {
                'rankme': {'values': [], 'ci_lower': [], 'ci_upper': []},
                'clid': {'values': [], 'ci_lower': [], 'ci_upper': []},
                'alphareq': {'values': [], 'ci_lower': [], 'ci_upper': []},
                'lidar': {'values': [], 'ci_lower': [], 'ci_upper': []}
            }
        }

        for iteration in sorted_iterations:
            if iteration in all_metrics and 'task_agnostic' in all_metrics[iteration]:
                ta_metrics = all_metrics[iteration]['task_agnostic']

                for metric_name in ['rankme', 'clid', 'alphareq', 'lidar']:
                    if metric_name in ta_metrics:
                        task_agnostic_summary['metrics'][metric_name]['values'].append(
                            ta_metrics[metric_name].get('mean', ta_metrics[metric_name].get('final_value', None))
                        )
                        task_agnostic_summary['metrics'][metric_name]['ci_lower'].append(
                            ta_metrics[metric_name].get('ci_lower', None)
                        )
                        task_agnostic_summary['metrics'][metric_name]['ci_upper'].append(
                            ta_metrics[metric_name].get('ci_upper', None)
                        )
                    else:
                        task_agnostic_summary['metrics'][metric_name]['values'].append(None)
                        task_agnostic_summary['metrics'][metric_name]['ci_lower'].append(None)
                        task_agnostic_summary['metrics'][metric_name]['ci_upper'].append(None)
            else:
                for metric in ['rankme', 'clid', 'alphareq', 'lidar']:
                    task_agnostic_summary['metrics'][metric]['values'].append(None)
                    task_agnostic_summary['metrics'][metric]['ci_lower'].append(None)
                    task_agnostic_summary['metrics'][metric]['ci_upper'].append(None)

        task_agnostic_summary_path = os.path.join(summaries_dir, "task_agnostic_summary.json")
        with open(task_agnostic_summary_path, 'w') as f:
            json.dump(task_agnostic_summary, f, indent=2)

        x = list(range(len(sorted_iterations)))

        # Create plots for each task-agnostic metric
        for metric_name, metric_label in [('rankme', 'RankMe'), ('clid', 'CLID'), ('alphareq', 'Alpha-ReQ'), ('lidar', 'LiDAR')]:
            plt.figure(figsize=(10, 6))
            y = task_agnostic_summary['metrics'][metric_name]['values']
            ci_lower = task_agnostic_summary['metrics'][metric_name]['ci_lower']
            ci_upper = task_agnostic_summary['metrics'][metric_name]['ci_upper']

            valid_indices = [i for i, val in enumerate(y) if val is not None]

            if valid_indices:
                valid_x = [x[i] for i in valid_indices]
                valid_y = [y[i] for i in valid_indices]
                valid_ci_indices = [i for i in valid_indices if ci_lower[i] is not None and ci_upper[i] is not None]

                if valid_ci_indices:
                    valid_ci_x = [x[i] for i in valid_ci_indices]
                    valid_ci_y = [y[i] for i in valid_ci_indices]
                    lower_err = [valid_ci_y[idx] - ci_lower[i] for idx, i in enumerate(valid_ci_indices)]
                    upper_err = [ci_upper[i] - valid_ci_y[idx] for idx, i in enumerate(valid_ci_indices)]
                    plt.errorbar(valid_ci_x, valid_ci_y, yerr=[lower_err, upper_err],
                                fmt='o-', capsize=5, label=f'{metric_label} with 95% CI')
                else:
                    plt.plot(valid_x, valid_y, 'o-', label=metric_label)

            plt.xlabel('Checkpoint')
            plt.ylabel(f'{metric_label} Value')
            plt.title(f'{metric_label} vs. Checkpoint')
            plt.xticks(x, [it.replace('iteration_', '') for it in sorted_iterations], rotation=45)
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(summaries_dir, f"{metric_name}.png"), dpi=300, bbox_inches='tight')
            plt.close()
    else:
        print("No task-agnostic metrics found, skipping task-agnostic summary")

    print("Summary tables and plots created successfully")
