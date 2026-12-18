"""Разреженный граф и локальное приближение Personalized PageRank."""
import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from tqdm.auto import tqdm


@njit
def top(ptr, idx, val, start, k):
    # Поддерживаем отсортированный top-k. Равные веса разрешаем по индексу.
    dest = np.full((len(ptr)-1, k), -1, np.int32)
    score = np.zeros(dest.shape, np.float32)
    for r in range(len(dest)):
        for e in range(ptr[r], ptr[r+1]):
            j, x = idx[e], val[e]
            if j == start+r or x <= 0 or x < score[r,-1]:
                continue
            t = k
            while t and (x > score[r,t-1] or (x == score[r,t-1] and j < dest[r,t-1])):
                if t < k:
                    dest[r,t], score[r,t] = dest[r,t-1], score[r,t-1]
                t -= 1
            if t < k:
                dest[r,t], score[r,t] = j, x
    return dest, score


def history(d):
    h = d['h']
    mat = csr_matrix(((h > 0).astype(np.float32), np.abs(h)-1, d['hp']),
                     shape=(len(d['users']), len(d['ids'])))
    mat.eliminate_zeros()
    mat.sort_indices()
    return mat


def graph(d, degree=30):
    mat = history(d)
    rev = mat.T.tocsr()
    n = mat.shape[1]
    neighbors = np.empty((n, degree), np.int32)
    weight = np.empty((n, degree), np.float32)
    # Не материализуем весь квадрат каталога.
    for start in tqdm(range(0,n,512), desc='Граф', mininterval=5):
        b = rev[start:start+512] @ mat
        neighbors[start:start+512], weight[start:start+512] = top(
            b.indptr, b.indices, b.data, start, degree)
    return dict(neighbors=neighbors, weight=weight, likes=np.diff(rev.indptr),
                views=np.bincount(np.abs(d['h'])-1, minlength=n))


def sparse_rows(ids, weights, n):
    count = (ids >= 0).sum(1)
    mask = ids >= 0
    return csr_matrix((weights[mask], ids[mask], np.r_[0,count.cumsum()]), shape=(len(ids),n))


def ppr(g, k=60, alpha=.85, steps=4):
    # На каждом шаге оставляем k направлений и массу в исходной вершине.
    ids, w = g['neighbors'], g['weight']
    n = len(ids)
    p = sparse_rows(ids, w/np.maximum(w.sum(1,keepdims=True),1), n)
    dangling = np.diff(p.indptr) == 0
    dst = np.empty((n,k),np.int32)
    values = np.empty((n,k),np.float32)
    for start in tqdm(range(0,n,512),desc='Локальный PPR',mininterval=5):
        stop = min(start+512,n)
        r = np.arange(stop-start)
        src = start+r
        prob = csr_matrix((np.ones(len(r),np.float32),(r,src)),shape=(len(r),n))
        for step in range(steps):
            # Потерянная масса тупиков возвращается в опору.
            back = 1-alpha+alpha*(prob @ dangling.astype(np.float32))
            nxt = (prob @ p)*alpha
            back += np.asarray(nxt[r,src]).ravel()
            j, s = top(nxt.indptr,nxt.indices,nxt.data,start,k)
            if step+1 < steps:
                norm = back+s.sum(1)
                prob = sparse_rows(np.column_stack((src,j)).astype(np.int32),
                                   np.column_stack((back,s))/norm[:,None],n)
        dst[start:stop], values[start:stop] = j,s
    return dict(dst=dst, ppr=values)
