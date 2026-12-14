#Copyright 2026 Esteban Alfaro
#
#Licensed under the Apache License, Version 2.0 (the "License");
#you may not use this file except in compliance with the License.
#You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
#Unless required by applicable law or agreed to in writing, software
#distributed under the License is distributed on an "AS IS" BASIS,
#WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#See the License for the specific language governing permissions and
#limitations under the License.
#==============================================================

"""Functions for K-medians clustering.
December 11, 2026

Functions:
   init_centroids: Initial centroids drawn uniformly randomly within the range of each feature.
   dist_manhattan: Compute Manhattan distances from every point to every centroid.
   labeling: Labeling each point to the index of the nearest centroid.
   update_centroids: Move each centroid to the median of the points assigned to it.
   kmedians: Clustering of a feature matrix with the k-median algorithm.
"""

import numpy as np

def init_centroids(M, n_clusters, rng=None):
    """Initial centroids drawn uniformly randomly within the range of each feature.

    Args:
         M: Feature matrix, shape (n_points, n_features).
         n_clusters: number of clusters
         rng: Optional numpy generator, for reproducible results.

    Returns:
         Array of shape (n_clusters, n_features)
    """
    
    if n_clusters <= 0:
        raise ValueError("n_clusters must be positive")
    if rng is None:
        rng = np.random.default_rng()

    low = M.min(axis=0) # shape (n_features)
    high = M.max(axis=0)

    return rng.uniform(low, high, size=(n_clusters, M.shape[1]))


def dist_manhattan(M, Cts):
    """Compute Manhattan distances from every point to every centroid.
    
       Args:
           M: Feature matrix, shape (n_points, n_features).
           Cts: centroids, shape (n_clusters, n_features)
    
       Returns:
           Array of shape (n_points, n_clusters) where entry [i,k], is
           the distance from point i to centroid k
       """

    if M.shape[1] != Cts.shape[1]:
        raise ValueError(
            f"Feature mismatch: M has {M.shape[1]} features, "
            f"Cts has {Cts.shape[1]}"
        )
    
    diff = M[:, None, :] - Cts[None, :, :] # (n_points, n_clusters, n_features)

    return np.absolute(diff, out=diff).sum(axis=2) # Manhattan formula


def labeling(dists):
    """ Labeling each point to the index of the nearest centroid.
    
        Args:
            dists: distances, shape (n_points, n_clusters).
        Returns:
            Array of shape (n_points) where entry (i), is the label of
            the corresponding nearest centroid
    """
    
    return np.argmin(dists, axis=1)


def update_centroids(M, labels, centroids):
    """ Move each centroid to the median of the points assigned to it.
    
        Args:
            M: Feature matrix, shape (n_points, n_features).
            labels: integer array, shape (n_points,). labels[i], is the
                    index of the nearest centroid of point i
            centroids: current centroids, shape(n_clusters, n_features).
                       Used as fallback for clusters that received no points
        Returns:
            New centroids, shape (n_clusters, n_features)
    """

    new_centroids = centroids.copy()
    
    for k in range(centroids.shape[0]):
        members = M[labels == k]
        if len(members) > 0:
            new_centroids[k] = np.median(members, axis=0)
        #else: empty cluster, keep the previous centroid

    return new_centroids


# ---- k-medians driver -----

def kmedians(M, n_clusters, tol=1e-4, max_iter=300, seed=None):
    """Cluster the rows of M with the k-medians algorithm.

    Args:
        M: Feature matrix, shape (n_points, n_features).
        n_clusters: Number of clusters.
        tol: Stop when no centroid moves more than this distance.
        max_iter: Maximum number of iterations.
        seed: Seed for reproducible initial centroids.

    Returns:
        labels: Array of shape (n_points,), cluster index of each point.
        centroids: Array of shape (n_clusters, n_features).
        inertia: Sum of Manhattan distances from each point to its centroid.
        n_iter: Number of iterations performed.
    """

    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")
    
    rng = np.random.default_rng(seed) 
    centroids = init_centroids(M, n_clusters, rng)

    for n_iter in range(1, max_iter + 1):
        dists = dist_manhattan(M, centroids)
        labels = labeling(dists)
        new_centroids = update_centroids(M, labels, centroids)
        shift = np.abs(new_centroids - centroids).sum(axis=1) #one distance per centroid
        centroids = new_centroids
        
        if shift.max() < tol: #every centroid moved less than tol
            break
        
    dists = dist_manhattan(M, centroids)
    labels = labeling(dists)    
    inertia = dists[np.arange(len(M)), labels].sum() #sum of Manhattan distances
        
    return labels, centroids, inertia, n_iter
