"""Контрольные точки на Drive. Формат npz без сериализации Python-объектов."""
import time
import os
import subprocess
import hashlib
import threading
from pathlib import Path
import gc
import psutil
import numpy as np


def gpu_memory():
    try:
        row = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total',
              '--format=csv,noheader,nounits'],text=True,stderr=subprocess.DEVNULL,timeout=4)
        return tuple(map(int,row.splitlines()[0].split(',')))
    except (OSError,ValueError,IndexError,subprocess.SubprocessError):
        return (0,0)


def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


class Run:
    def __init__(self,folder,config):
        # Изменение программного кода, параметров или устройства сбрасывает все зависимости.
        key = hashlib.sha256(repr(config).encode())
        for path in sorted(Path(__file__).parent.glob('*.py')):
            key.update(path.read_bytes())
        self.root = Path(folder)/key.hexdigest()[:16]
        self.root.mkdir(parents=True,exist_ok=True)
        self.records = []
        self.has_gpu = gpu_memory()[1] > 0

    def stage(self,name,compute):
        path = self.root/(name+'.npz')
        tag = path.with_suffix('.sha256')
        gc.collect()
        start = time.monotonic()
        stop = threading.Event()
        proc = psutil.Process()
        peak = [0,0]
        def monitor():
            while True:
                peak[0] = max(peak[0],proc.memory_info().rss)
                if self.has_gpu:
                    peak[1] = max(peak[1],gpu_memory()[0])
                if stop.wait(2):
                    return
        thread = threading.Thread(target=monitor,daemon=True)
        thread.start()
        try:
            cached = path.is_file() and tag.is_file() and checksum(path)==tag.read_text()
            if cached:
                with np.load(path,allow_pickle=False) as f:
                    result = dict(f)
            else:
                # Если этап был прерван, старые зависимые прогнозы использовать нельзя.
                for later in self.root.glob('*.sha256'):
                    if later.stem > name:
                        later.unlink()
                result = compute()
                tmp = path.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    np.savez(f,**result)
                tag.unlink(missing_ok=True)
                os.replace(tmp,path)
                tag.write_text(checksum(path))
        finally:
            stop.set()
            thread.join()
        rss = max(peak[0],proc.memory_info().rss)/2**30
        secs = time.monotonic()-start
        status = 'из кеша' if cached else 'расчёт'
        self.records.append([name,status,round(secs,2),round(rss,2),peak[1]])
        print(f'{name} · {status} · {secs:.1f} с · RAM {rss:.2f} ГиБ · GPU {peak[1]} МиБ')
        return result
