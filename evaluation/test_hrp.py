import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
import scipy.spatial.distance as ssd

def get_quasi_diag(link):
    # Sort clustering linkage to quasi-diagonalize the covariance matrix
    link = link.astype(int)
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    num_items = link[-1, 3]
    while sort_ix.max() >= num_items:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        df0 = sort_ix[sort_ix >= num_items]
        i = df0.index
        j = df0.values - num_items
        sort_ix[i] = link[j, 0]
        df0 = pd.Series(link[j, 1], index=i + 1)
        sort_ix = pd.concat([sort_ix, df0])
        sort_ix = sort_ix.sort_index()
        sort_ix.index = range(sort_ix.shape[0])
    return sort_ix.tolist()

def get_cluster_var(cov, c_items):
    # Calculate variance of a cluster using inverse variance weights
    cov_c = cov.iloc[c_items, c_items]
    w_ = 1.0 / np.diag(cov_c)
    w_ /= w_.sum()
    w_ = w_.reshape(-1, 1)
    c_var = np.dot(np.dot(w_.T, cov_c), w_)[0, 0]
    return c_var

def get_rec_bisection(cov, sort_ix):
    # Recursive bisection to allocate weights
    w = pd.Series(1.0, index=sort_ix)
    c_items = [sort_ix]
    while len(c_items) > 0:
        c_items = [i[j:k] for i in c_items for j, k in ((0, len(i) // 2), (len(i) // 2, len(i))) if len(i) > 1]
        for i in range(0, len(c_items), 2):
            c_items0 = c_items[i]  # Left cluster
            c_items1 = c_items[i+1] # Right cluster
            var0 = get_cluster_var(cov, c_items0)
            var1 = get_cluster_var(cov, c_items1)
            alpha = 1 - var0 / (var0 + var1)
            w[c_items0] *= alpha
            w[c_items1] *= (1 - alpha)
    return w

# Test with random data
np.random.seed(42)
num_assets = 10
returns = np.random.normal(0, 0.02, (252, num_assets))
cov = pd.DataFrame(np.cov(returns, rowvar=False))
corr = pd.DataFrame(np.corrcoef(returns, rowvar=False))

# Calculate Distance Matrix
dist = np.sqrt(0.5 * (1.0 - corr))
dist_condensed = ssd.squareform(dist.values, force='tovector', checks=False)

# Linkage
link = sch.linkage(dist_condensed, method='single')
sort_ix = get_quasi_diag(link)
w = get_rec_bisection(cov, sort_ix)
print("HRP Weights:\n", w.sort_index())
