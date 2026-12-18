"""Обучение на наблюдаемых ответах. Одна строка — пользователь, опора и кандидат."""
import numpy as np
from numba import njit
from catboost import CatBoostClassifier, CatBoostError
from tqdm.auto import tqdm

NAMES = ['PPR','Общие лайки','Жаккар','Условная частота','Оценки статьи',
         'Лайки статьи','Сглаженная доля','TF-IDF','LSA','Релевантность']


@njit
def observed(base,dst,rel,tau,y,yp):
    # Два прохода вместо выделения памяти под все возможные тройки.
    offsets = np.zeros(base.size+1,np.int64)
    flags = np.zeros(len(dst),np.int32)
    indices = np.empty(0,np.int32)
    labels = np.empty(0,np.int8)
    for run in range(2):
        flags[:] = 0
        cursor = 0
        for u in range(len(base)):
            for code in y[yp[u]:yp[u+1]]:
                flags[abs(code)-1] = (u+1 if code > 0 else -u-1)
            for b,i in enumerate(base[u]):
                if i >= 0:
                    for t,j in enumerate(dst[i]):
                        if j < 0:
                            break
                        if rel[i,t] >= tau and abs(flags[j]) == u+1:
                            if run:
                                indices[cursor] = i*dst.shape[1]+t
                                labels[cursor] = flags[j] > 0
                            cursor += 1
                offsets[u*base.shape[1]+b+1] = cursor
        if run == 0:
            indices = np.empty(cursor,np.int32)
            labels = np.empty(cursor,np.int8)
    return indices,labels,offsets


def features(ix,g,p,r):
    i,t = divmod(ix,p['dst'].shape[1])
    j = p['dst'][i,t]
    assert np.all(j >= 0)
    a,b = g['likes'][i],g['likes'][j]
    views = g['views'][j]
    c = r['counts'][i,t]
    prior = g['likes'].sum()/g['views'].sum()
    return np.asarray([p['ppr'][i,t],c,c/np.maximum(a+b-c,1),c/np.maximum(a,1),
                       np.log1p(views),np.log1p(b),(b+20*prior)/(views+20),
                       r['lex'][i,t],r['sem'][i,t],r['rel'][i,t]],np.float32).T.copy()


@njit
def group_eval(offsets,y,rel,attr):
    # Все группы с хотя бы одним лайком. Отдельный срез — группы с обоими классами.
    stats = np.zeros((2,3))
    for group in range(len(offsets)-1):
        a,b = offsets[group],offsets[group+1]
        likes = y[a:b].sum()
        if likes == 0:
            continue
        ideal = sum_discount(min(10,likes))
        both = likes < b-a
        stats[0,0] += 1
        if both:
            stats[1,0] += 1
        for k,s in enumerate((rel,attr)):
            order = np.argsort(-s[a:b],kind='mergesort')
            dcg = 0.
            for rank in range(min(10,b-a)):
                dcg += y[a+order[rank]]/np.log2(rank+2.)
            stats[0,k+1] += dcg/ideal
            if both:
                stats[1,k+1] += dcg/ideal
    for k in range(2):
        if stats[k,0]:
            stats[k,1:] /= stats[k,0]
    return stats


@njit
def sum_discount(n):
    total = 0.
    for i in range(n):
        total += 1/np.log2(i+2.)
    return total


def train(d,g,p,r,base,tau,seed,gpu):
    def sample(k):
        return observed(base,p['dst'],r['rel'],tau,d[k],d[k+'p'])
    it,yt,_ = sample('a')
    iv,yv,ptr = sample('v')
    assert len(np.unique(yt)) == len(np.unique(yv)) == 2
    xt,xv = features(it,g,p,r), features(iv,g,p,r)
    def fit(device):
        model = CatBoostClassifier(task_type=device,iterations=400,depth=6,learning_rate=.06,
                    random_seed=seed,loss_function='Logloss',early_stopping_rounds=35,
                    allow_writing_files=False,thread_count=2,verbose=100)
        model.fit(xt,yt,eval_set=(xv,yv),use_best_model=True)
        return model
    device = 'GPU' if gpu else 'CPU'
    try:
        model = fit(device)
    except CatBoostError as exc:
        if not gpu:
            raise
        print('Не удалось обучить на GPU, перезапуск на CPU.',str(exc)[:250])
        device = 'CPU'
        model = fit(device)
    attr = np.full(p['dst'].shape,-1,np.float32)
    kept = np.flatnonzero(r['rel'] >= tau)
    for start in tqdm(range(0,len(kept),100000),desc='Прогнозы',mininterval=5):
        ix = kept[start:start+100000]
        attr.ravel()[ix] = model.predict_proba(features(ix,g,p,r),thread_count=2)[:,1]
    grouped = group_eval(ptr,yv,r['rel'].ravel()[iv],attr.ravel()[iv])
    return dict(attr=attr,grouped=grouped,importance=model.get_feature_importance(),
                trees=np.array(model.tree_count_),device=np.array(device),
                sample=np.array([[len(yt),yt.mean()],[len(yv),yv.mean()]]))
