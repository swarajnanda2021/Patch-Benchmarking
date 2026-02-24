import os
import gc
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from sklearn.metrics import (
    roc_auc_score, confusion_matrix, f1_score,
    roc_curve, precision_recall_curve, average_precision_score
)
from scipy.optimize import minimize_scalar


def optimize_class_threshold_youdens_j_index(y_true_binary, y_pred_proba):
    """
    Optimize classification threshold using Youden's J-index

    Args:
        y_true_binary: Binary ground truth labels
        y_pred_proba: Predicted probabilities

    Returns:
        optimal_threshold: Threshold that maximizes Youden's J-index
    """
    def objective(threshold):
        y_pred = (y_pred_proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true_binary, y_pred).ravel()
        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)
        j_index = sensitivity + specificity - 1
        return -j_index  # We negate because we want to maximize J index

    result = minimize_scalar(objective, bounds=(0, 1), method='bounded')
    return result.x


def evaluate_classification_dataset_monte_carlo(
    features,
    labels,
    num_classes,
    device,
    seed,
    n_iterations=20,  # Number of Monte Carlo iterations
    test_size=0.2,    # Fixed at 20% test size
    weight_decay_values=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
    learning_rate=0.1,
    early_stop_patience=10,
    max_epochs=100,
    batch_size=64,
    metrics_file=None
):
    """
    Evaluate classification performance using Monte Carlo cross-validation with class-balanced splits.

    Args:
        features: Feature tensor of shape [n_samples, feature_dim]
        labels: Labels tensor of shape [n_samples]
        num_classes: Number of classes
        device: Device to run computations on
        seed: Random seed for reproducibility
        n_iterations: Number of Monte Carlo iterations
        test_size: Fraction of data to use for testing (fixed at 0.2 for 80/20 split)
        weight_decay_values: List of weight decay values to try
        learning_rate: Learning rate for optimizer
        early_stop_patience: Number of epochs with no improvement before stopping
        max_epochs: Maximum number of epochs to train
        batch_size: Batch size for training
        metrics_file: Path to save metrics

    Returns:
        metrics: Dictionary of metrics with error bars
    """
    # Check if metrics already exist
    if metrics_file and os.path.exists(metrics_file):
        print(f"Monte Carlo metrics already exist at {metrics_file}, loading...")
        with open(metrics_file, 'r') as f:
            return json.load(f)

    # Set seed for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Initialize metrics storage
    all_metrics = []

    # For logging/tracking progress
    iteration_progress = tqdm(total=n_iterations, desc="Monte Carlo iterations")

    # Get class distribution for balanced sampling
    class_indices = {}
    for c in range(num_classes):
        class_indices[c] = (labels == c).nonzero().squeeze(1).cpu().numpy()

    # Run Monte Carlo iterations
    for iteration in range(n_iterations):
        # Create class-balanced train/test split indices
        test_indices = []
        train_indices = []

        # For each class, take test_size % for test set
        for c in range(num_classes):
            if c in class_indices and len(class_indices[c]) > 0:
                # Shuffle indices for this class
                indices = np.random.permutation(class_indices[c])
                # Calculate test size for this class
                n_test = int(len(indices) * test_size)
                # Ensure at least one sample per class in both sets if possible
                if len(indices) > 1:
                    n_test = max(1, min(n_test, len(indices) - 1))
                    test_indices.extend(indices[:n_test])
                    train_indices.extend(indices[n_test:])
                else:
                    # If only one sample, put it in train set
                    train_indices.extend(indices)

        # Convert to tensors for indexing
        test_indices = torch.tensor(test_indices, device='cpu', dtype=torch.long)
        train_indices = torch.tensor(train_indices, device='cpu', dtype=torch.long)

        # Skip iteration if not enough samples or classes in either set
        train_labels = labels[train_indices]
        test_labels = labels[test_indices]

        train_classes = torch.unique(train_labels)
        test_classes = torch.unique(test_labels)

        if len(train_classes) < 2 or len(test_classes) < 2:
            print(f"  Warning: Not enough classes in split (train: {len(train_classes)}, test: {len(test_classes)})")
            iteration_progress.update(1)
            continue

        # Create train and test sets
        X_train, y_train = features[train_indices], labels[train_indices]
        X_test, y_test = features[test_indices], labels[test_indices]

        # Print split statistics
        print(f"\nIteration {iteration+1}/{n_iterations}")
        print(f"  Train set: {len(X_train)} samples")
        print(f"  Test set: {len(X_test)} samples")

        unique_train, counts_train = torch.unique(y_train, return_counts=True)
        unique_test, counts_test = torch.unique(y_test, return_counts=True)

        print(f"  Train class distribution: {dict(zip(unique_train.cpu().numpy(), counts_train.cpu().numpy()))}")
        print(f"  Test class distribution: {dict(zip(unique_test.cpu().numpy(), counts_test.cpu().numpy()))}")

        # Move to device
        X_train, X_test = X_train.to(device), X_test.to(device)
        y_train, y_test = y_train.to(device), y_test.to(device)

        # Split train into train/validation for early stopping
        val_size = int(len(X_train) * 0.2)  # 20% of train for validation
        # Ensure balanced validation set
        val_indices = []
        final_train_indices = []

        # Get class indices in the training set
        train_class_indices = {}
        for c in range(num_classes):
            train_class_indices[c] = (y_train == c).nonzero().squeeze(1).cpu().numpy()

        # For each class, take 20% for validation
        for c in range(num_classes):
            if c in train_class_indices and len(train_class_indices[c]) > 0:
                indices = np.random.permutation(train_class_indices[c])
                n_val = int(len(indices) * 0.2)
                # Ensure at least one sample per class in both sets if possible
                if len(indices) > 1:
                    n_val = max(1, min(n_val, len(indices) - 1))
                    val_indices.extend(indices[:n_val])
                    final_train_indices.extend(indices[n_val:])
                else:
                    # If only one sample, put it in final train set
                    final_train_indices.extend(indices)

        # Create final train and validation sets
        if len(val_indices) > 0 and len(final_train_indices) > 0:
            X_train_final = X_train[final_train_indices]
            y_train_final = y_train[final_train_indices]
            X_val = X_train[val_indices]
            y_val = y_train[val_indices]
        else:
            # Fallback to random split if balanced split fails
            indices = torch.randperm(len(X_train))
            X_train_final = X_train[indices[val_size:]]
            y_train_final = y_train[indices[val_size:]]
            X_val = X_train[indices[:val_size]]
            y_val = y_train[indices[:val_size]]

        # Create DataLoaders
        train_dataset = torch.utils.data.TensorDataset(X_train_final, y_train_final)
        val_dataset = torch.utils.data.TensorDataset(X_val, y_val)
        test_dataset = torch.utils.data.TensorDataset(X_test, y_test)

        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=batch_size
        )
        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=batch_size
        )

        # Try different weight decay values
        best_val_metrics = None
        best_model_state = None
        best_weight_decay = None

        for weight_decay in weight_decay_values:
            print(f"  Trying weight decay: {weight_decay}")

            # Initialize model
            model = nn.Linear(features.shape[1], num_classes).to(device)
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )

            # Initialize early stopping
            best_val_acc = 0.0
            patience_counter = 0
            best_model_state_for_wd = None

            # Training loop
            for epoch in range(max_epochs):
                # Train
                model.train()
                for batch_X, batch_y in train_loader:
                    optimizer.zero_grad()
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()

                # Validate
                model.eval()
                all_val_outputs = []
                all_val_labels = []

                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        outputs = model(batch_X)
                        all_val_outputs.append(outputs)
                        all_val_labels.append(batch_y)

                all_val_outputs = torch.cat(all_val_outputs)
                all_val_labels = torch.cat(all_val_labels)
                _, predicted = torch.max(all_val_outputs, 1)

                # Calculate metrics
                val_acc = (predicted == all_val_labels).float().mean().item()

                # Early stopping check
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    patience_counter = 0
                    best_model_state_for_wd = {k: v.cpu() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1

                if patience_counter >= early_stop_patience:
                    print(f"    Early stopping at epoch {epoch+1}")
                    break

            # Load best model for this weight decay
            model.load_state_dict(best_model_state_for_wd)
            model.to(device)

            # Evaluate on validation set
            model.eval()
            with torch.no_grad():
                outputs = model(X_val)
                probs = F.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)

                # Calculate metrics
                accuracy = (predicted == y_val).float().mean().item()

                # Calculate other metrics with error handling
                try:
                    if num_classes == 2:
                        auc = roc_auc_score(y_val.cpu().numpy(), probs[:, 1].cpu().numpy())
                    else:
                        auc = roc_auc_score(
                            y_val.cpu().numpy(),
                            probs.cpu().numpy(),
                            multi_class='ovr',
                            average='weighted'
                        )
                except Exception as e:
                    print(f"    Warning: AUC calculation failed: {e}")
                    auc = None

                try:
                    weighted_f1 = f1_score(
                        y_val.cpu().numpy(),
                        predicted.cpu().numpy(),
                        average='weighted'
                    )
                except Exception as e:
                    print(f"    Warning: F1 calculation failed: {e}")
                    weighted_f1 = None

                print(f"    Validation accuracy: {accuracy:.4f}")

            # Update best model across weight decays
            if best_val_metrics is None or accuracy > best_val_acc:
                best_val_metrics = {'val_accuracy': accuracy, 'val_auc': auc, 'val_f1': weighted_f1}
                best_model_state = best_model_state_for_wd
                best_weight_decay = weight_decay

            # Clean up
            del model, optimizer
            torch.cuda.empty_cache()

        # Skip iteration if no valid model was found
        if best_model_state is None:
            print("  No valid model found for this iteration")
            iteration_progress.update(1)
            continue

        print(f"  Best weight decay: {best_weight_decay}, Val Accuracy: {best_val_metrics['val_accuracy']:.4f}")

        # Evaluate on test set using best model
        model = nn.Linear(features.shape[1], num_classes).to(device)
        model.load_state_dict(best_model_state)
        model.eval()

        # Test set evaluation
        with torch.no_grad():
            all_outputs = []
            all_labels = []

            for batch_X, batch_y in test_loader:
                outputs = model(batch_X)
                all_outputs.append(outputs)
                all_labels.append(batch_y)

            all_outputs = torch.cat(all_outputs)
            all_labels = torch.cat(all_labels)
            probs = F.softmax(all_outputs, dim=1)
            _, predicted = torch.max(all_outputs, 1)

            # Calculate metrics
            accuracy = (predicted == all_labels).float().mean().item()

            # Calculate other metrics with error handling
            try:
                if num_classes == 2:
                    auc = roc_auc_score(all_labels.cpu().numpy(), probs[:, 1].cpu().numpy())
                else:
                    auc = roc_auc_score(
                        all_labels.cpu().numpy(),
                        probs.cpu().numpy(),
                        multi_class='ovr',
                        average='weighted'
                    )
            except Exception as e:
                print(f"  Warning: Test AUC calculation failed: {e}")
                auc = None

            try:
                weighted_f1 = f1_score(
                    all_labels.cpu().numpy(),
                    predicted.cpu().numpy(),
                    average='weighted'
                )
            except Exception as e:
                print(f"  Warning: Test F1 calculation failed: {e}")
                weighted_f1 = None

            # Calculate confusion matrix
            try:
                cm = confusion_matrix(all_labels.cpu().numpy(), predicted.cpu().numpy())
                cm_list = cm.tolist()
            except Exception as e:
                print(f"  Warning: Confusion matrix calculation failed: {e}")
                cm_list = []

            print(f"  Test accuracy: {accuracy:.4f}")
            if auc is not None:
                print(f"  Test AUC: {auc:.4f}")
            if weighted_f1 is not None:
                print(f"  Test F1: {weighted_f1:.4f}")

        # Store metrics for this iteration
        iteration_metrics = {
            'iteration': iteration,
            'weight_decay': float(best_weight_decay),
            'val_accuracy': float(best_val_metrics['val_accuracy']),
            'val_auc': float(best_val_metrics['val_auc']) if best_val_metrics['val_auc'] is not None else None,
            'val_f1': float(best_val_metrics['val_f1']) if best_val_metrics['val_f1'] is not None else None,
            'test_accuracy': float(accuracy),
            'test_auc': float(auc) if auc is not None else None,
            'test_f1': float(weighted_f1) if weighted_f1 is not None else None,
            'confusion_matrix': cm_list,
            'n_train': int(len(X_train_final)),
            'n_val': int(len(X_val)),
            'n_test': int(len(X_test))
        }

        all_metrics.append(iteration_metrics)

        # Clean up
        del model, X_train, y_train, X_test, y_test, X_train_final, y_train_final, X_val, y_val
        del train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader
        torch.cuda.empty_cache()
        gc.collect()

        # Save intermediate results
        if metrics_file is not None:
            interim_file = metrics_file.replace('.json', f'_interim_{iteration}.json')
            os.makedirs(os.path.dirname(interim_file), exist_ok=True)
            with open(interim_file, 'w') as f:
                interim_metrics = calculate_aggregate_metrics(all_metrics)
                interim_metrics['completed_iterations'] = iteration + 1
                interim_metrics['all_iterations'] = all_metrics
                json.dump(interim_metrics, f, indent=2)

        iteration_progress.update(1)

    iteration_progress.close()

    # Calculate aggregate metrics
    final_metrics = calculate_aggregate_metrics(all_metrics)
    final_metrics['completed_iterations'] = len(all_metrics)
    final_metrics['attempted_iterations'] = n_iterations
    final_metrics['all_iterations'] = all_metrics

    # Save final metrics
    if metrics_file is not None:
        os.makedirs(os.path.dirname(metrics_file), exist_ok=True)
        with open(metrics_file, 'w') as f:
            json.dump(final_metrics, f, indent=2)

    return final_metrics


def calculate_aggregate_metrics(all_metrics):
    """
    Calculate aggregate metrics from multiple Monte Carlo iterations.

    Args:
        all_metrics: List of metrics dictionaries from Monte Carlo iterations

    Returns:
        aggregate_metrics: Dictionary of aggregate metrics with error bars
    """
    if not all_metrics:
        return {}

    # Extract metrics
    accuracies = [m['test_accuracy'] for m in all_metrics]
    aucs = [m['test_auc'] for m in all_metrics if m['test_auc'] is not None]
    f1s = [m['test_f1'] for m in all_metrics if m['test_f1'] is not None]

    # Calculate statistics
    aggregate_metrics = {
        'accuracy': {
            'mean': float(np.mean(accuracies)),
            'std': float(np.std(accuracies)),
            'ci_95': [float(np.percentile(accuracies, 2.5)),
                     float(np.percentile(accuracies, 97.5))],
            'values': accuracies
        },
        'auc': {
            'mean': float(np.mean(aucs)) if aucs else None,
            'std': float(np.std(aucs)) if aucs else None,
            'ci_95': [float(np.percentile(aucs, 2.5)),
                     float(np.percentile(aucs, 97.5))] if aucs else None,
            'values': aucs
        },
        'f1': {
            'mean': float(np.mean(f1s)) if f1s else None,
            'std': float(np.std(f1s)) if f1s else None,
            'ci_95': [float(np.percentile(f1s, 2.5)),
                     float(np.percentile(f1s, 97.5))] if f1s else None,
            'values': f1s
        }
    }

    return aggregate_metrics


def evaluate_classification_dataset_test(
    train_features,
    train_labels,
    test_features,
    test_labels,
    num_classes,
    device,
    weight_decay_values=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
    learning_rate=0.1,
    early_stop_patience=10,
    max_epochs=100,
    batch_size=64,
    val_split=0.15,
    metrics_file=None
):
    """
    Evaluate classification performance on a test set with early stopping.

    Args:
        train_features: Training features
        train_labels: Training labels
        test_features: Test features
        test_labels: Test labels
        num_classes: Number of classes
        device: Device to use
        weight_decay_values: List of weight decay values to try
        learning_rate: Learning rate for optimizer
        early_stop_patience: Number of epochs with no improvement before stopping
        max_epochs: Maximum number of epochs to train
        batch_size: Batch size for training
        val_split: Percentage of train data to use for validation
        metrics_file: Path to save metrics

    Returns:
        metrics: Dictionary of test metrics
    """
    # Check if metrics already exist
    if metrics_file and os.path.exists(metrics_file):
        print(f"Classification test metrics already exist at {metrics_file}, skipping evaluation")
        with open(metrics_file, 'r') as f:
            return json.load(f)

    # Move data to device
    train_features = train_features.to(device)
    train_labels = train_labels.to(device)
    test_features = test_features.to(device)
    test_labels = test_labels.to(device)

    # Split training data into train and validation
    val_size = int(len(train_features) * val_split)

    # Use stratified sampling for validation split
    stratified_indices = {}
    for label in torch.unique(train_labels):
        label_indices = (train_labels == label).nonzero().squeeze(1)
        stratified_indices[label.item()] = label_indices

    val_indices = []
    train_indices = []

    # Get stratified validation indices
    for label, indices in stratified_indices.items():
        n_val = int(len(indices) * val_split)
        val_idx = indices[:n_val]
        train_idx = indices[n_val:]
        val_indices.extend(val_idx.tolist())
        train_indices.extend(train_idx.tolist())

    # Create train and validation sets
    X_train_final = train_features[train_indices]
    y_train_final = train_labels[train_indices]
    X_val = train_features[val_indices]
    y_val = train_labels[val_indices]

    # Create DataLoaders
    train_dataset = torch.utils.data.TensorDataset(X_train_final, y_train_final)
    val_dataset = torch.utils.data.TensorDataset(X_val, y_val)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size
    )

    # Try different weight decay values
    best_val_metrics = None
    best_model_state = None
    best_weight_decay = None

    for weight_decay in weight_decay_values:
        print(f"Trying weight decay: {weight_decay}")

        # Initialize model
        model = nn.Linear(train_features.shape[1], num_classes).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Initialize early stopping
        best_val_acc = 0.0
        patience_counter = 0
        best_model_state_for_wd = None

        # Training loop
        for epoch in range(max_epochs):
            # Train
            model.train()
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

            # Validate
            model.eval()
            all_val_outputs = []
            all_val_labels = []

            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    outputs = model(batch_X)
                    all_val_outputs.append(outputs)
                    all_val_labels.append(batch_y)

            all_val_outputs = torch.cat(all_val_outputs)
            all_val_labels = torch.cat(all_val_labels)
            _, predicted = torch.max(all_val_outputs, 1)

            # Calculate metrics
            val_acc = (predicted == all_val_labels).float().mean().item()

            # Early stopping check
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                best_model_state_for_wd = {k: v.cpu() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1

            if patience_counter >= early_stop_patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

        # Load best model for this weight decay
        model.load_state_dict(best_model_state_for_wd)
        model.to(device)

        # Evaluate on validation set
        model.eval()
        with torch.no_grad():
            outputs = model(X_val)
            probs = F.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            # Calculate metrics
            accuracy = (predicted == y_val).float().mean().item()

            print(f"  Validation accuracy: {accuracy:.4f}")

        # Update best model across weight decays
        if best_val_metrics is None or accuracy > best_val_acc:
            best_val_metrics = {'val_accuracy': accuracy}
            best_model_state = best_model_state_for_wd
            best_weight_decay = weight_decay

    print(f"Best weight decay: {best_weight_decay}, Val Accuracy: {best_val_metrics['val_accuracy']:.4f}")

    # Load best model
    model = nn.Linear(train_features.shape[1], num_classes).to(device)
    model.load_state_dict(best_model_state)

    # Train on full training set with best hyperparameters
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=best_weight_decay
    )

    # Create DataLoader for full training set
    full_train_dataset = torch.utils.data.TensorDataset(train_features, train_labels)
    full_train_loader = torch.utils.data.DataLoader(
        full_train_dataset, batch_size=batch_size, shuffle=True
    )

    # Initialize early stopping for final training
    best_val_acc = best_val_metrics['val_accuracy']
    patience_counter = 0
    best_final_model_state = best_model_state

    # Training loop for full training set
    for epoch in range(max_epochs):
        # Train
        model.train()
        for batch_X, batch_y in full_train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

        # Validate on validation set
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val)
            _, val_predicted = torch.max(val_outputs, 1)
            val_acc = (val_predicted == y_val).float().mean().item()

        # Early stopping check
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_final_model_state = {k: v.cpu() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= early_stop_patience:
            print(f"Early stopping final training at epoch {epoch+1}")
            break

    # Load best model for evaluation
    model.load_state_dict(best_final_model_state)
    model.to(device)

    # Evaluate best model on test set
    model.eval()
    with torch.no_grad():
        outputs = model(test_features)
        probs = F.softmax(outputs, dim=1)
        _, predicted = torch.max(outputs, 1)

        # Calculate metrics
        accuracy = (predicted == test_labels).float().mean().item()

        # For binary classification, find optimal threshold using Youden's J-index
        if num_classes == 2:
            test_labels_np = test_labels.cpu().numpy()
            probs_np = probs[:, 1].cpu().numpy()
            auc = roc_auc_score(test_labels_np, probs_np)

            # Calculate optimal threshold using Youden's J-index
            optimal_threshold = optimize_class_threshold_youdens_j_index(test_labels_np, probs_np)
            binary_preds = (probs_np >= optimal_threshold).astype(int)

            # Calculate metrics with optimal threshold
            tn, fp, fn, tp = confusion_matrix(test_labels_np, binary_preds).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

            # PR curve metrics
            precision, recall, _ = precision_recall_curve(test_labels_np, probs_np)
            ap = average_precision_score(test_labels_np, probs_np)

            # Calculate F1 with optimal threshold
            weighted_f1 = f1_score(test_labels_np, binary_preds, average='weighted')

            # Calculate confusion matrix with optimal threshold
            cm = confusion_matrix(test_labels_np, binary_preds)

            metrics = {
                'accuracy': float(accuracy),
                'auc': float(auc),
                'weighted_f1': float(weighted_f1),
                'confusion_matrix': cm.tolist(),
                'best_weight_decay': float(best_weight_decay),
                'val_accuracy': float(best_val_acc),
                'optimal_threshold': float(optimal_threshold),
                'sensitivity': float(sensitivity),
                'specificity': float(specificity),
                'average_precision': float(ap)
            }
        else:
            # For multiclass classification
            auc = roc_auc_score(
                test_labels.cpu().numpy(),
                probs.cpu().numpy(),
                multi_class='ovr',
                average='weighted'
            )

            # Calculate F1 scores
            weighted_f1 = f1_score(
                test_labels.cpu().numpy(),
                predicted.cpu().numpy(),
                average='weighted'
            )

            # Calculate confusion matrix
            cm = confusion_matrix(test_labels.cpu().numpy(), predicted.cpu().numpy())

            metrics = {
                'accuracy': float(accuracy),
                'auc': float(auc),
                'weighted_f1': float(weighted_f1),
                'confusion_matrix': cm.tolist(),
                'best_weight_decay': float(best_weight_decay),
                'val_accuracy': float(best_val_acc)
            }

    # Save metrics if path is provided
    if metrics_file is not None:
        os.makedirs(os.path.dirname(metrics_file), exist_ok=True)
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)

    return metrics
