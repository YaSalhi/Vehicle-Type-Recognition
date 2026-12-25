"""Journalisation commune de l'application et des scripts.

Usage :
    from src.utils import get_logger
    log = get_logger(__name__)
    log.info("Modèle chargé : %s", chemin)

Niveau par défaut : INFO, modifiable par la variable d'environnement
`VTR_LOG_LEVEL` (DEBUG, INFO, WARNING, ERROR). Les messages vont sur la sortie
d'erreur ; un fichier peut être ajouté avec `log_file` (les fichiers `*.log`
ne sont pas versionnés).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

ROOT_LOGGER = "vtr"
FORMAT = "%(asctime)s %(levelname)-7s %(name)s : %(message)s"


def get_logger(name: str | None = None, level: str | int | None = None,
               log_file: str | Path | None = None) -> logging.Logger:
    """Logger rattaché à « vtr », configuré une seule fois (pas de messages en double)."""
    root = logging.getLogger(ROOT_LOGGER)
    if not getattr(root, "_vtr_configured", False):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(FORMAT, datefmt="%H:%M:%S"))
        root.addHandler(handler)
        root.propagate = False
        root._vtr_configured = True
    level = level or os.environ.get("VTR_LOG_LEVEL", "INFO")
    root.setLevel(level.upper() if isinstance(level, str) else level)
    if log_file is not None:
        log_file = Path(log_file).resolve()
        known = {getattr(h, "baseFilename", None) for h in root.handlers}
        if str(log_file) not in known:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(logging.Formatter(FORMAT))
            root.addHandler(fh)
    if not name or name == ROOT_LOGGER:
        return root
    return root.getChild(name.removeprefix(ROOT_LOGGER + "."))
