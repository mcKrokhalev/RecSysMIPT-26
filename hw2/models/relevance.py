"""Слабая текстовая разметка и логистическая регрессия."""
import numpy as np
from numba import njit
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm
from .data import rows


def texts(folder, ids, seed):
    # Хеширование не требует растущего словаря. Коллизии возможны.
    lookup = {int(j):i for i,j in enumerate(ids)}
    titles = ['']*len(ids)
    docs = ['']*len(ids)
    for row in tqdm(rows(folder/'item_meta.gz'), desc='Статьи', mininterval=5):
        i = lookup.get(int(row['itemId']))
        if i is not None:
            titles[i] = row['title'][:130]
            docs[i] = (titles[i]+' '+row['content'][:900]).strip()
    tf = HashingVectorizer(n_features=2**18, alternate_sign=False, norm=None,
                           dtype=np.float32).transform(docs)
    x = TfidfTransformer(sublinear_tf=True).fit_transform(tf)
    x.sort_indices()
    with threadpool_limits(2):
        z = normalize(TruncatedSVD(32,n_iter=4,random_state=seed).fit_transform(x))
    return dict(titles=np.array(titles), z=z, ptr=x.indptr, idx=x.indices, val=x.data)


@njit
def similarities(dst, ptr, idx, val, z):
    # Скалярное произведение двух разреженных строк без копирования матрицы.
    lex = np.zeros(dst.shape,np.float32)
    sem = np.zeros_like(lex)
    for i in range(len(dst)):
        for t in range(dst.shape[1]):
            j = dst[i,t]
            if j < 0:
                break
            a, b = ptr[i],ptr[j]
            while a < ptr[i+1] and b < ptr[j+1]:
                if idx[a] == idx[b]:
                    lex[i,t] += val[a]*val[b]
                    a += 1
                    b += 1
                elif idx[a] < idx[b]:
                    a += 1
                else:
                    b += 1
            sem[i,t] = np.dot(z[i],z[j])
    return lex,sem


@njit
def common(dst, ptr, idx):
    out = np.zeros(dst.shape,np.float32)
    for i in range(len(dst)):
        for t in range(dst.shape[1]):
            j = dst[i,t]
            if j < 0:
                break
            a,b = ptr[i],ptr[j]
            while a < ptr[i+1] and b < ptr[j+1]:
                if idx[a] == idx[b]:
                    out[i,t] += 1
                    a += 1
                    b += 1
                elif idx[a] < idx[b]:
                    a += 1
                else:
                    b += 1
    return out


def fit(d, g, p, text, seed):
    from .candidates import history
    dst = p['dst']
    rev = history(d).T.tocsr()
    counts = common(dst, rev.indptr, rev.indices)
    lex, sem = similarities(dst, text['ptr'], text['idx'], text['val'], text['z'])
    # Статья может встречаться только в одной части разметки.
    rng = np.random.default_rng(seed)
    group = rng.choice(3,len(dst),p=[.7,.15,.15]).astype(np.int8)
    valid = np.diff(text['ptr']) > 0
    same = (group[:,None] == group[dst]) & valid[:,None] & valid[dst] & (dst >= 0)
    part = np.where(same,group[:,None],-1).astype(np.int8)
    tr = part == 0
    thresholds = np.array([np.quantile(x[tr],.65) for x in (lex,sem)])
    labels = (lex > thresholds[0]) & (sem > thresholds[1])
    # Псевдометки не используются как признаки. Сходства текстов доступны
    # только второй модели, где целевая переменная — реакция человека.
    likes = g['likes'].astype(np.float32)
    a, b = likes[:,None], likes[dst]
    features = np.stack([p['ppr'],counts,counts/np.maximum(a+b-counts,1),
                         counts/np.sqrt(np.maximum(a*b,1)),counts/np.maximum(a,1)],axis=2)
    scaler = StandardScaler()
    model = LogisticRegression(class_weight='balanced',random_state=seed,max_iter=250)
    rel = np.zeros(dst.shape,np.float32)
    with threadpool_limits(2):
        model.fit(scaler.fit_transform(features[tr]), labels[tr])
        for start in range(0,len(dst),2048):
            sl = slice(start,start+2048)
            x = scaler.transform(features[sl].reshape(-1,5))
            rel[sl] = model.predict_proba(x)[:,1].reshape(rel[sl].shape)
    rel[dst < 0] = -1
    return dict(rel=rel, label=labels, part=part, thresholds=thresholds, lex=lex, sem=sem,
                counts=counts, coef=model.coef_, intercept=model.intercept_,
                mean=scaler.mean_, scale=scaler.scale_)
