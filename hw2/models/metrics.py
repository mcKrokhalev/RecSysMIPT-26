"""Макроусреднение. Пропуски генератора не уменьшают знаменатель."""
from array import array
import numpy as np
from numba import njit
from tqdm.auto import tqdm
from .data import rows, parse


def test_labels(folder,d):
    lookup = {str(j):i+1 for i,j in enumerate(d['ids'])}
    buf, ptr = array('i'), [0]
    for u,row in enumerate(tqdm(rows(folder/'user_ratings.gz'),desc='Финальные цели',mininterval=5)):
        assert int(row['userId']) == d['users'][u]
        # Неизвестные статьи тоже входят в знаменатель как пропуски.
        buf.extend(lookup.get(j,len(lookup)+1) for j,y in parse(row['testRatings']).items() if y == 1)
        ptr.append(len(buf))
    assert len(ptr) == len(d['users'])+1
    return dict(t=np.frombuffer(buf,np.int32),tp=np.asarray(ptr))


@njit
def evaluate(pred,h,hp,y,yp,n):
    assert len(pred)+1 == len(hp) == len(yp)
    seen = np.full(n,-1,np.int32)
    pos = seen.copy()
    used = seen.copy()
    discounts = 1/np.log2(np.arange(pred.shape[1])+2.)
    ideal = np.cumsum(discounts)
    recall = ndcg = 0.
    count = total = removed = unknown = 0
    for u in range(len(pred)):
        for x in h[hp[u]:hp[u+1]]:
            seen[abs(x)-1] = u
        relevant = 0
        for x in y[yp[u]:yp[u+1]]:
            if x <= 0:
                continue
            j = x-1
            if j >= n:
                unknown += 1
            elif seen[j] == u:
                removed += 1
                continue
            else:
                pos[j] = u
            relevant += 1
        hits = 0
        dcg = 0.
        for rank,j in enumerate(pred[u]):
            if j == -1:
                continue
            assert 0 <= j < n and seen[j] != u and used[j] != u
            used[j] = u
            if pos[j] == u:
                hits += 1
                dcg += discounts[rank]
        if relevant:
            total += relevant
            count += 1
            recall += hits/relevant
            ndcg += dcg/ideal[min(relevant,len(ideal))-1]
    assert count > 0
    return recall/count, ndcg/count, count, total, removed, unknown


def quality(pred,d,labels,key):
    return evaluate(pred,d['h'],d['hp'],labels[key],labels[key+'p'],len(d['ids']))


def tune(d,g,p,r,base):
    from .recommend import predict
    report = []
    for tau in tqdm([0.,.3,.4,.5,.6,.7],desc='Порог'):
        pred,_ = predict(d,g,p,r,base,p['ppr'],tau,100)
        rec,_,users,total,removed,_ = quality(pred,d,d,'v')
        kept = r['rel'] >= tau
        mask = kept & (r['part']==1)
        report.append([tau,mask.sum(),r['label'][mask].mean() if mask.any() else 0.,
                       kept.sum()/len(kept),rec])
    best = max((row for row in report if row[4] >= .9*report[0][4] and row[1] >= 100),
               key=lambda x:x[2],default=report[0])
    return dict(grid=np.array(report),tau=np.array(best[0]), cohort=np.array([users,total,removed]))
