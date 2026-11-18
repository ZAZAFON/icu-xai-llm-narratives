# -*- coding: utf-8 -*-
"""Run metadata for every experiment (2026-10-27).

Each run writes one JSON file next to its outputs with: platform / package / GPU versions,
LLM platform + model version (if any), start and end time, datasets (path, size, sha256),
hyper-parameters and other parameter values, and the sha256 of the scripts that ran.

Usage:
    from run_metadata import RunLog
    with RunLog('out/run_metadata.json', experiment='retrain_check', scripts=[__file__],
                datasets={'full_step2': path}, hyperparameters=HP, parameters={...},
                llm=None) as run:
        ...                       # experiment
        run.results['note'] = ... # optional, saved with the metadata
The file is written at start (status "running") and rewritten at the end ("finished" or "failed").
"""
import datetime as _dt, hashlib, json, os, platform, socket, sys, traceback

_TZ = _dt.timezone(_dt.timedelta(hours=8))


def now():
    return _dt.datetime.now(_TZ).isoformat(timespec='seconds')


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def file_info(path):
    if not os.path.exists(path):
        return {'path': path, 'exists': False}
    st = os.stat(path)
    info = {'path': os.path.abspath(path), 'bytes': st.st_size,
            'modified': _dt.datetime.fromtimestamp(st.st_mtime, _TZ).isoformat(timespec='seconds')}
    if os.path.isfile(path):
        info['sha256'] = sha256(path)
    return info


def environment():
    env = {'os': platform.platform(), 'cpu': platform.processor(), 'host': socket.gethostname(),
           'python': sys.version.split()[0], 'python_executable': sys.executable, 'packages': {}}
    # version of the module actually imported (the env has stale duplicate dist-info folders, so
    # importlib.metadata can report the wrong one); dist metadata only when there is no __version__
    from importlib import import_module, metadata
    for mod_name, dist in (('numpy', 'numpy'), ('pandas', 'pandas'), ('sklearn', 'scikit-learn'), ('torch', 'torch'),
                           ('joblib', 'joblib'), ('lime', 'lime'), ('shap', 'shap'), ('openai', 'openai'), ('scipy', 'scipy')):
        try:
            mod = sys.modules.get(mod_name) or import_module(mod_name)
        except Exception:
            continue
        v = getattr(mod, '__version__', None)
        if v is None:
            try:
                v = metadata.version(dist)
            except metadata.PackageNotFoundError:
                v = '?'
        env['packages'][dist] = v
    torch = sys.modules.get('torch')
    if torch is not None:
        env['cuda'] = torch.version.cuda
        env['cudnn'] = torch.backends.cudnn.version()
        env['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return env


class RunLog:
    def __init__(self, path, *, experiment, scripts, datasets=None, hyperparameters=None,
                 parameters=None, llm=None, notes=None):
        self.path = path
        self.results = {}
        self.meta = {
            'experiment': experiment,
            'started': None, 'finished': None, 'duration_s': None, 'status': None,
            'command': ' '.join([sys.executable] + sys.argv),
            'environment': environment(),
            # llm: {'platform': 'OpenAI API', 'model': 'gpt-6.1-sol', 'temperature': ..., 'max_tokens': ...}
            'llm': llm or 'not used',
            'datasets': {k: file_info(v) for k, v in (datasets or {}).items()},
            'hyperparameters': hyperparameters or {},
            'parameters': parameters or {},
            'scripts': {os.path.basename(s): file_info(s) for s in scripts},
            'notes': notes,
        }

    def _write(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        self.meta['results'] = self.results
        with open(self.path, 'w', encoding='utf-8') as f:
            json.dump(self.meta, f, indent=1, ensure_ascii=False, default=str)

    def __enter__(self):
        self._t0 = _dt.datetime.now(_TZ)
        self.meta['started'] = self._t0.isoformat(timespec='seconds')
        self.meta['status'] = 'running'
        self._write()
        print(f'[run_metadata] {self.path}', flush=True)
        return self

    def __exit__(self, exc_type, exc, tb):
        t1 = _dt.datetime.now(_TZ)
        self.meta['finished'] = t1.isoformat(timespec='seconds')
        self.meta['duration_s'] = round((t1 - self._t0).total_seconds())
        self.meta['status'] = 'finished' if exc_type is None else 'failed'
        if exc_type is not None:
            self.meta['error'] = ''.join(traceback.format_exception(exc_type, exc, tb))[-4000:]
        self._write()
        return False
