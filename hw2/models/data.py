"""Чтение CSV по строкам. В памяти остаются только компактные числовые массивы."""
from array import array
from pathlib import Path
import csv
import gzip
import hashlib
import shutil
import subprocess
import tarfile

import numpy as np
import orjson
from tqdm.auto import tqdm

URL = 'https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1'
SHA = 'fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3'


FILES = {
    'user_ratings.gz': '8afabc963b71a85efc91381a6986a444e2ca7f084aeb63902a07784da87a62e7',
    'item_meta.gz': 'de7e4f7461105221c85ffcbfef3c54a1cfa5b2677a7b5d25bc01faea0865cfa7',
}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def download(folder):
    """Приоритет имеют проверенные файлы на Drive, затем архив и загрузка."""
    from tempfile import TemporaryDirectory
    import os

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, expected in FILES.items():
        path = folder/name
        if not path.is_file():
            missing.append(name)
        elif digest(path) != expected:
            raise ValueError(f'Повреждён или отличается от исходного {path}. Замените его проверенной копией.')
    if not missing:
        print('Оба файла проверены по SHA-256. Dropbox не требуется.')
        return folder

    hint = f'Поместите {", ".join(missing)} в {folder} без распаковки и повторите ячейку.'
    with TemporaryDirectory() as temp:
        archive = folder/'zen_dataset.tar.gz'
        if not archive.is_file() or digest(archive) != SHA:
            # Не сохраняем страницы ошибок Dropbox на Google Drive.
            archive = Path(temp)/'zen_dataset.tar.gz'
            try:
                subprocess.run(['curl','-fsSL','--retry','2','--connect-timeout','20',
                                URL,'-o',str(archive)],check=True)
            except (OSError,subprocess.CalledProcessError) as e:
                raise RuntimeError('Не удалось скачать архив Дзена. '+hint) from e
            if digest(archive) != SHA:
                with archive.open('rb') as f:
                    head = f.read(16384).lower()
                if b'link temporarily disabled' in head:
                    reason = 'Dropbox временно отключил ссылку.'
                elif b'<html' in head:
                    reason = 'Dropbox вернул HTML вместо архива.'
                else:
                    reason = 'Архив не прошёл проверку SHA-256.'
                raise ValueError(f'{reason} Получено {archive.stat().st_size} байт. '+hint)
        with tarfile.open(archive,'r:gz') as z:
            for obj in z:
                name = Path(obj.name).name
                if obj.isfile() and name in missing:
                    tmp = folder/(name+'.part')
                    try:
                        with z.extractfile(obj) as src, tmp.open('wb') as out:
                            shutil.copyfileobj(src,out)
                        if digest(tmp) != FILES[name]:
                            raise ValueError(f'Ошибка проверки {name}. '+hint)
                        os.replace(tmp,folder/name)
                        missing.remove(name)
                    finally:
                        tmp.unlink(missing_ok=True)
        if missing:
            raise ValueError('Отсутствуют файлы в архиве. '+hint)
    return folder


def rows(path):
    csv.field_size_limit(100_000_000)
    with gzip.open(path, 'rt', encoding='utf8', newline='') as f:
        yield from csv.DictReader(f)


def parse(raw):
    # В архиве ключи — десятичные строки в одинарных кавычках.
    return orjson.loads(raw.replace("'", '"'))


def prepare(folder, seed):
    rng = np.random.default_rng(seed)
    index, users = {}, []
    buffers = {k: array('i') for k in 'hav'}
    offsets = {k: [0] for k in buffers}
    for row in tqdm(rows(folder/'user_ratings.gz'), desc='Все истории', mininterval=5):
        users.append(int(row['userId']))
        d = parse(row['trainRatings'])
        if not d.values() or not set(d.values()) <= {0, 1}:
            raise ValueError('Неожиданные оценки')
        # Модуль кода равен индексу + 1, знак различает лайк и отказ.
        codes = np.fromiter((index.setdefault(j, len(index)+1) * (2*y-1)
                             for j, y in d.items()), dtype=np.int32, count=len(d))
        rng.shuffle(codes)
        a, b = len(d)*3//5, len(d)*4//5
        for k, part in zip('hav', (codes[:a], codes[a:b], codes[b:])):
            buffers[k].frombytes(part.tobytes())
            offsets[k].append(len(buffers[k]))
    assert len(users) == len(set(users))
    result = {k: np.frombuffer(buf, np.int32) for k, buf in buffers.items()}
    result.update({k+'p': np.asarray(v, np.int64) for k, v in offsets.items()})
    result.update(users=np.array(users, np.int64), ids=np.asarray(list(index), np.int64))
    return result
