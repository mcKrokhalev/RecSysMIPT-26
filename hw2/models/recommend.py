"""Сборка выдачи без плотной матрицы пользователь × статья."""
import numpy as np
from numba import njit


@njit
def anchors(h, hp, limit=10):
    # Истории уже случайно перемешаны. Берём первые положительные оценки.
    out = np.full((len(hp)-1,limit), -1,np.int32)
    for u in range(len(out)):
        k = 0
        for code in h[hp[u]:hp[u+1]]:
            if code > 0:
                out[u,k] = code-1
                k += 1
                if k == limit:
                    break
    return out


@njit
def collect(h,hp,base,dst,scores,rel,tau,k,pop,fill=False,baseline=False):
    n = len(pop)
    out = np.full((len(base),k), -1,np.int32)
    known = np.full(n,-1,np.int32)
    best = np.full(n,-1.,np.float32)
    items = np.empty(base.shape[1]*dst.shape[1],np.int32)
    filled = 0
    for u in range(len(base)):
        for code in h[hp[u]:hp[u+1]]:
            known[abs(code)-1] = u
        size = 0
        if not baseline:
            for i in base[u]:
                if i < 0:
                    break
                for t in range(dst.shape[1]):
                    j = dst[i,t]
                    if j < 0:
                        break
                    if known[j] == u or rel[i,t] < tau:
                        continue
                    if best[j] < 0:
                        items[size] = j
                        size += 1
                    best[j] = max(best[j],scores[i,t])
        # Стабильная сортировка сохраняет порядок первого появления при равенстве.
        ids = items[:size]
        if size:
            order = np.argsort(-best[ids],kind='mergesort')
            for t in range(min(k,size)):
                j = ids[order[t]]
                out[u,t] = j
                known[j] = u
            for j in ids:
                best[j] = -1
        if fill and size < k:
            filled += 1
            for j in pop:
                if known[j] != u:
                    out[u,size] = j
                    size += 1
                    if size == k:
                        break
    return out, filled


def predict(d,g,p,r,base,values,tau,k,fill=False,baseline=False):
    pop = np.argsort(-g['likes'],kind='stable')
    return collect(d['h'],d['hp'],base,p['dst'],values,r['rel'],tau,k,pop,fill,baseline)


def final(d,g,p,r,base,tau,attr):
    variants = [(p['ppr'],0.,True),(p['ppr'],0.,False),(p['ppr'],tau,False),
                (r['rel'],tau,False),(attr,tau,False)]
    lists, counts = [], []
    for values,cut,baseline in variants:
        out,n = predict(d,g,p,r,base,values,cut,10,True,baseline)
        assert (out >= 0).all()
        lists.append(out)
        counts.append(n)
    return dict(lists=np.stack(lists),filled=np.array(counts))
