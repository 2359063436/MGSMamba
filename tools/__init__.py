"""Tool runners — lazy imports to avoid pulling optional deps at module load time."""


def test_net(*args, **kwargs):
    from .runner import test_net as _fn
    return _fn(*args, **kwargs)


def pretrain_run_net(*args, **kwargs):
    from .runner_pretrain import run_net as _fn
    return _fn(*args, **kwargs)


def finetune_run_net(*args, **kwargs):
    from .runner_finetune import run_net as _fn
    return _fn(*args, **kwargs)


def test_run_net(*args, **kwargs):
    from .runner_finetune import test_net as _fn
    return _fn(*args, **kwargs)


def svm_run_net(*args, **kwargs):
    from .runner_svm import run_net as _fn
    return _fn(*args, **kwargs)


def fewshot_run_net(*args, **kwargs):
    from .runner_fewshot import run_net as _fn
    return _fn(*args, **kwargs)


def tsne_run_net(*args, **kwargs):
    from .runner_tsne import tsne_net as _fn
    return _fn(*args, **kwargs)


def seg_run_net(*args, **kwargs):
    from .runner_seg import run_net as _fn
    return _fn(*args, **kwargs)
