import numpy as np
import torch

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from scipy.stats import entropy


def original_twonn_dimension(data, return_xy=False):
    """
    Calculates intrinsic dimension of the provided data points with the TWO-NN algorithm.

    -----------
    Parameters:

    data : 2d array-like
        2d data matrix. Samples on rows and features on columns.

    return_xy : bool (default=False)
        Whether to return also the coordinate vectors used for the linear fit.

    -----------
    Returns:

    d : int
        Intrinsic dimension of the dataset according to TWO-NN.

    x : 1d array (optional)
        Array with the -log(mu) values.

    y : 1d array (optional)
        Array with the -log(F(mu_{sigma(i)})) values.

    -----------
    References:

    [1] E. Facco, M. d'Errico, A. Rodriguez & A. Laio
        Estimating the intrinsic dimension of datasets by a minimal neighborhood information (https://doi.org/10.1038/s41598-017-11873-y)


    """


    data = np.array(data)

    N = len(data)

    #mu = r2/r1 for each data point
    mu = []
    for i,x in enumerate(data):

        dist = np.sort(np.sqrt(np.sum((x-data)**2, axis=1)))
        r1, r2 = dist[dist>0][:2]

        mu.append((i+1,r2/r1))


    #permutation function
    sigma_i = dict(zip(range(1,len(mu)+1), np.array(sorted(mu, key=lambda x: x[1]))[:,0].astype(int)))

    mu = dict(mu)

    #cdf F(mu_{sigma(i)})
    F_i = {}
    for i in mu:
        F_i[sigma_i[i]] = i/N

    #fitting coordinates
    x = np.log([mu[i] for i in sorted(mu.keys())])
    y = np.array([1-F_i[i] for i in sorted(mu.keys())])

    #avoid having log(0)
    x = x[y>0]
    y = y[y>0]

    y = -1*np.log(y)

    #fit line through origin to get the dimension
    d = np.linalg.lstsq(np.vstack([x, np.zeros(len(x))]).T, y, rcond=None)[0][0]

    if return_xy:
        return d, x, y
    else:
        return d



def twonn_dimension(data, return_xy=False, min_threshold=1e-10):
    """
    Calculates intrinsic dimension with TWO-NN algorithm, skipping problematic points.

    Args:
        data: Input data matrix
        return_xy: Whether to return fitting coordinates
        min_threshold: Minimum distance to consider valid (skip if r1 < this)

    Returns:
        d: Intrinsic dimension or feature dimension as fallback
    """
    data = np.array(data)
    N = len(data)

    # mu = r2/r1 for each data point, now with safety checks
    mu = []
    for i, x in enumerate(data):
        try:
            dist = np.sort(np.sqrt(np.sum((x-data)**2, axis=1)))
            # Extract non-zero distances
            non_zero_dist = dist[dist > min_threshold]

            # Skip if we don't have at least 2 valid neighbors
            if len(non_zero_dist) < 2:
                continue

            r1, r2 = non_zero_dist[:2]
            mu.append((i+1, r2/r1))
        except Exception:
            # Skip any point causing errors
            continue

    # Skip dimension calculation if we don't have enough valid points
    if len(mu) < 3:
        return data.shape[1]  # Return feature dimension as fallback

    # Continue with original algorithm using only valid points
    sigma_i = dict(zip(range(1, len(mu)+1), np.array(sorted(mu, key=lambda x: x[1]))[:,0].astype(int)))
    mu = dict(mu)

    # cdf F(mu_{sigma(i)})
    F_i = {}
    for i in mu:
        F_i[sigma_i[i]] = i/N

    # fitting coordinates
    x = np.log([mu[i] for i in sorted(mu.keys())])
    y = np.array([1-F_i[i] for i in sorted(mu.keys())])

    # avoid having log(0)
    x = x[y>0]
    y = y[y>0]
    y = -1*np.log(y)

    # Handle case where fitting might fail
    try:
        # Original fitting code
        d = np.linalg.lstsq(np.vstack([x, np.zeros(len(x))]).T, y, rcond=None)[0][0]

        # Add validation of result
        if not np.isfinite(d) or d <= 0:
            return data.shape[1]  # Return feature dimension as fallback
    except np.linalg.LinAlgError:
        # Return feature dimension if SVD fails
        return data.shape[1]

    if return_xy:
        return d, x, y
    else:
        return d

def compute_clid(test_features):
    """
    Calculate CLID metric with robust handling of edge cases.

    Args:
        test_features: Feature matrix (tensor)

    Returns:
        cl: Contrastive learning intrinsic dimensionality
        global_d: Global intrinsic dimensionality
    """
    # Convert PyTorch tensor to NumPy array if necessary
    X = test_features.numpy() if hasattr(test_features, 'numpy') else np.array(test_features)

    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)
    train_samples = int(0.8 * X_std.shape[0])  # 80% of the data for training
    X_train = X_std[:train_samples]
    X_val = X_std[train_samples:]

    kmeans = MiniBatchKMeans(n_clusters=int(np.sqrt(X_std.shape[0])), n_init='auto')
    kmeans.fit(X_train)
    tr_clusters = kmeans.predict(X_train)
    val_clusters = kmeans.predict(X_val)

    clf = KNeighborsClassifier(n_neighbors=1)
    clf.fit(X_train, tr_clusters)
    val_knn_labels = clf.predict(X_val)

    cl = accuracy_score(val_clusters, val_knn_labels)

    # Calculate dimensionality with robust batch handling
    global_d_values = []
    for i in range(0, X_std.shape[0], 1000):
        batch = X_std[i:i+1000]
        if len(batch) >= 3:  # Only process batch if it has enough points
            dim = twonn_dimension(batch, min_threshold=1e-10)
            global_d_values.append(dim)

    # Calculate mean from valid batches
    global_d = np.mean(global_d_values) if global_d_values else X_std.shape[1]

    return cl/global_d


def compute_lidar(test_features, delta=1e-5, eps=1e-8):
    """
    Calculate the LiDAR metric for feature representations.

    Args:
        test_features: Features with shape [n_samples, n_augmentations, feature_dim]
        delta: Small value for numerical stability
        eps: Small value to avoid division by zero

    Returns:
        lidar_metric: The computed LiDAR metric
    """
    # Convert PyTorch tensor to NumPy array if necessary
    if isinstance(test_features, torch.Tensor):
        test_features = test_features.cpu().numpy()

    # Don't assume a fixed number of augmentations
    n_samples, n_augmentations, feature_dim = test_features.shape

    # Reshape for LDA
    X = test_features.reshape(-1, feature_dim)
    y = np.repeat(np.arange(n_samples), n_augmentations)

    # Fit LDA
    lda = LinearDiscriminantAnalysis(solver='svd')
    lda.fit(X, y)

    # Calculate metric
    lda_matrix = lda.scalings_
    eigenvalues = np.linalg.eigvalsh(lda_matrix.T @ lda_matrix)
    normalized_eigenvalues = eigenvalues / (np.sum(eigenvalues) + eps)

    lidar_metric = np.exp(entropy(normalized_eigenvalues, base=np.e))

    return lidar_metric



def compute_rankme(embeddings, eps=1e-8, max_subset_size=10000):
    """Calculate RankMe metric with a maximum subset size to limit memory usage"""
    # Convert PyTorch tensor to NumPy array if necessary
    if not isinstance(embeddings, torch.Tensor):
        embeddings = torch.tensor(embeddings)

    # Limit number of embeddings to prevent memory issues
    n_embed = embeddings.shape[0]
    if n_embed > max_subset_size:
        # Use random subset
        subset_ind = torch.randperm(n_embed)[:max_subset_size]
        embeddings = embeddings[subset_ind]

    # Compute singular values efficiently
    centered = embeddings - embeddings.mean(dim=0, keepdim=True)
    cov = torch.mm(centered.T, centered) / (embeddings.shape[0] - 1)
    eigenvalues = torch.linalg.eigvalsh(cov)
    # Convert eigenvalues to singular values (sqrt of eigenvalues)
    singular_values = torch.sqrt(eigenvalues.clamp(min=0))

    # Normalize singular values
    normalized_singular_values = singular_values / (singular_values.sum() + eps)

    # Compute RankMe metric
    rankme_metric = torch.exp(-torch.sum(normalized_singular_values * torch.log(normalized_singular_values + eps)))

    return rankme_metric



def compute_alphareq(test_features):

    # The fast method
    # Step 1: Center the features by subtracting the mean
    centered_f_thetas = test_features - test_features.mean(dim=0)

    # Step 2: Calculate the covariance matrix
    sigma_f_theta = torch.cov(centered_f_thetas.T) # exactly like equation in section 2.1 of paper because the features have been centered

    # Step 3: Calculate the eigenvalues of the empirical covariance matrix
    eigenvalues = torch.linalg.eigvals(sigma_f_theta)

    # Temporary fix for complex eigenvalues
    eigenvalues = torch.abs(eigenvalues)

    # Sort the eigenvalues in descending order
    eigvals_sorted,_ = torch.sort(eigenvalues, descending = True) # this is \lambda_j \in [\lambda_min, \lambda_max], and we've sorted them in descending order to fit

    # Step 4: Calculate the decay coefficient
    x = np.log(np.arange(1, len(eigvals_sorted)+1))
    y = np.log(eigvals_sorted.numpy())
    # remove untenable bits
    mask = np.isfinite(y)
    x = x[mask]
    y = y[mask]

    # linear regression
    slope, intercept = np.polyfit(x,y,1)
    # Calculate the R-squared value
    y_pred = slope * x + intercept
    ss_tot = np.sum((y - np.mean(y))**2)
    ss_res = np.sum((y - y_pred)**2)
    r_squared = 1 - (ss_res / ss_tot)
    # Calculate the standard error of the estimate
    n = len(x)
    std_error = np.sqrt(ss_res / (n - 2))

    # The negative of the slope is alpha
    alpha = -slope

    return {
        'alpha': alpha,
        'r_squared': r_squared,
        'std_error': std_error,
        'intercept': intercept
    }


# Backward-compatible aliases
calculate_clid_metric = compute_clid
calculate_lidar_metric = compute_lidar
calculate_rankme_metric = compute_rankme
calculate_alphareq_metric = compute_alphareq
