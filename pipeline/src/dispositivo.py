"""Detecção automática do dispositivo de execução (CUDA quando disponível, CPU caso contrário).

A variável de ambiente `A2_DEVICE` (ex.: `cpu` ou `cuda`) sobrescreve a detecção automática.
"""

import json
import os
import warnings


def _cuda_disponivel() -> bool:
    """Retorna True se há GPU CUDA disponível, sem exigir PyTorch instalado."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        pass

    try:
        from xgboost import XGBRegressor

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            modelo = XGBRegressor(
                n_estimators=1,
                max_depth=1,
                tree_method="hist",
                device="cuda",
                verbosity=0,
            )
            modelo.fit([[0.0], [1.0]], [0.0, 1.0])
            cfg = json.loads(modelo.get_booster().save_config())
            dispositivo = cfg.get("learner", {}).get("generic_param", {}).get("device", "")
            return dispositivo.startswith("cuda")
    except Exception:
        return False


def detectar_dispositivo() -> str:
    """Resolve o dispositivo ativo: `A2_DEVICE` se definida, senão `cuda` se disponível ou `cpu`."""
    forcado = os.environ.get("A2_DEVICE", "").strip().lower()
    if forcado:
        return forcado
    return "cuda" if _cuda_disponivel() else "cpu"


DISPOSITIVO = detectar_dispositivo()
