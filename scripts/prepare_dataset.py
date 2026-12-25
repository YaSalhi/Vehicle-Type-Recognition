"""Préparation du dataset : téléchargement, vérification, export.

Utilisation (depuis la racine du projet) :
    python scripts/prepare_dataset.py              # vérifie le dataset local
    python scripts/prepare_dataset.py --download   # le télécharge d'abord (Zenodo 6634554)
    python scripts/prepare_dataset.py --export     # sauvegarde aussi les tableaux prétraités

Étapes :
1. --download : télécharge l'archive décrite dans data/metadata/dataset_info.json,
   vérifie son MD5, l'extrait (7-Zip, ou tar intégré à Windows 10/11) et la place
   dans data/raw/Dataset_Vehicles. Ne touche à rien si ce dossier existe déjà.
2. Vérification : chaque image du split existe, aucune image identique dans
   deux lignes du split (sinon : mauvaise version du dataset), labels connus
   du mapping. Le split et le mapping sont créés s'ils n'existent pas.
3. --export : écrit data/processed/<train|validation|test>/arrays.npz
   (X, y, paths, class_names), avec le prétraitement commun, et les mêmes
   images en PNG dans data/processed/<train|validation|test>/<classe>/.

Code de sortie : 0 si tout est correct, 1 sinon.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (  # noqa: E402
    CLASS_MAPPING_JSON,
    PROCESSED_DIRS,
    PROCESSED_ROOT,
    SPLITS_CSV,
    clean_dataset,
    file_md5,
    list_images,
    load_arrays,
    load_class_mapping,
    load_splits,
    save_class_mapping,
    save_processed,
    save_processed_images,
    save_splits,
    split_dataset,
)

DATASET_INFO = PROJECT_ROOT / "data" / "metadata" / "dataset_info.json"
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "Dataset_Vehicles"


class PreparationError(Exception):
    """Erreur bloquante, affichée sans trace d'appel."""


def shown(path: Path) -> str:
    """Chemin relatif au projet si possible, sinon absolu (pour l'affichage)."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


# --------------------------------------------------------------------------
# 1. Téléchargement
# --------------------------------------------------------------------------
def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_extractor() -> list[str]:
    """Commande capable d'extraire un .rar : 7-Zip, sinon bsdtar (tar de Windows)."""
    candidates = [
        shutil.which("7z"),
        r"C:\Program Files\7-Zip\7z.exe",
        r"C:\Program Files (x86)\7-Zip\7z.exe",
    ]
    for exe in candidates:
        if exe and Path(exe).exists():
            return [exe, "x", "-y", "-bso0"]
    # Le tar de Windows (bsdtar/libarchive) lit le RAR ; celui de Git Bash (GNU) non.
    win_tar = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "tar.exe"
    for exe in (str(win_tar), shutil.which("bsdtar")):
        if exe and Path(exe).exists():
            return [exe, "-xf"]
    raise PreparationError(
        "Aucun outil pour extraire l'archive RAR : installer 7-Zip (https://www.7-zip.org)."
    )


def extract(archive: Path, dest: Path) -> None:
    cmd = find_extractor()
    if Path(cmd[0]).stem.lower() == "7z":
        args = cmd + [str(archive), f"-o{dest}"]
    else:
        args = cmd + [str(archive), "-C", str(dest)]
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:
        raise PreparationError(f"Échec de l'extraction ({args[0]}) :\n{result.stderr.strip()}")


def download_dataset(info: dict, target: Path) -> None:
    if target.exists():
        print(f"[téléchargement] {shown(target)} existe déjà : rien à faire.")
        return
    source, archive = info["source"], info["source"]["archive"]
    name = urllib.parse.quote(archive["fichier"])
    url = f"https://zenodo.org/api/records/{source['record']}/files/{name}/content"

    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        tmp = Path(tmp)
        rar = tmp / "dataset.rar"
        print(f"[téléchargement] {url}")
        urllib.request.urlretrieve(url, rar)

        md5 = md5_of(rar)
        if md5 != archive["md5"]:
            raise PreparationError(
                f"MD5 inattendu : {md5} (attendu {archive['md5']}). Archive corrompue ou modifiée."
            )
        print(f"[téléchargement] MD5 vérifié ({md5})")

        extracted = tmp / "extrait"
        extracted.mkdir()
        extract(rar, extracted)
        folder = extracted / archive["dossier_extrait"]
        if not folder.is_dir():
            raise PreparationError(f"Dossier '{archive['dossier_extrait']}' absent de l'archive.")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(folder), str(target))
    print(f"[téléchargement] dataset installé dans {shown(target)}")


# --------------------------------------------------------------------------
# 2. Vérification
# --------------------------------------------------------------------------
def ensure_metadata(root: Path, splits_csv: Path, mapping_json: Path) -> None:
    """Crée le split et le mapping s'ils n'existent pas (même logique que get_data)."""
    if not splits_csv.exists():
        df, report = clean_dataset(list_images(root))
        save_splits(split_dataset(df), root, splits_csv)
        print(f"[métadonnées] split créé : {splits_csv} | nettoyage : {report}")
    if not mapping_json.exists():
        labels = sorted(load_splits(splits_csv, root)["label"].unique())
        save_class_mapping(labels, mapping_json)
        print(f"[métadonnées] mapping créé : {mapping_json}")


def verify(root: Path, splits_csv: Path, mapping_json: Path) -> list[str]:
    """Renvoie la liste des problèmes trouvés (vide si tout est correct)."""
    if not root.is_dir():
        return [f"dataset absent : {root} (lancer avec --download)"]

    images = list_images(root)
    counts = images["label"].value_counts().sort_index().to_dict()
    print(f"[vérification] {len(images)} images trouvées : {counts}")

    ensure_metadata(root, splits_csv, mapping_json)
    split = load_splits(splits_csv, root)
    classes = load_class_mapping(mapping_json)
    problems = []

    missing = [p for p in split["path"] if not Path(p).exists()]
    if missing:
        problems.append(f"{len(missing)} images du split introuvables (ex. {missing[0]})")

    unknown = sorted(set(split["label"]) - set(classes))
    if unknown:
        problems.append(f"labels absents de {mapping_json.name} : {unknown}")

    if not missing:
        md5 = split["path"].map(file_md5)
        n_dup = int(md5.duplicated().sum())
        if n_dup:
            problems.append(
                f"{n_dup} images identiques dans le split : mauvaise version du dataset ? "
                "(attendu : Zenodo 6634554, voir docs/dataset_selection.md)"
            )

    sizes = split["split"].value_counts().to_dict()
    print(f"[vérification] split : {sizes} | classes : {classes}")
    return problems


# --------------------------------------------------------------------------
# 3. Export des tableaux prétraités
# --------------------------------------------------------------------------
def export_arrays(root: Path, splits_csv: Path, mapping_json: Path, out_root: Path) -> None:
    split = load_splits(splits_csv, root)
    classes = load_class_mapping(mapping_json)
    for name in PROCESSED_DIRS:
        part = split[split["split"] == name]
        X, y = load_arrays(part, classes)
        rel_paths = [Path(p).relative_to(root).as_posix() for p in part["path"]]
        out = save_processed(name, X, y, rel_paths, classes, out_root)
        print(f"[export] {shown(out)} : X={X.shape} {X.dtype}, y={y.shape}")
        img_dir = save_processed_images(name, X, rel_paths, out_root)
        print(f"[export] {shown(img_dir)} : {len(X)} images PNG")


# --------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--download", action="store_true", help="télécharger le dataset depuis Zenodo s'il est absent")
    parser.add_argument("--export", action="store_true", help="sauvegarder les tableaux prétraités dans data/processed/")
    parser.add_argument("--root", type=Path, default=RAW_ROOT, help="dossier du dataset (défaut : data/raw/Dataset_Vehicles)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    try:
        if args.download:
            download_dataset(json.loads(DATASET_INFO.read_text(encoding="utf-8")), root)
        problems = verify(root, Path(SPLITS_CSV), Path(CLASS_MAPPING_JSON))
        if problems:
            print("\nÉCHEC :")
            for p in problems:
                print(f"  - {p}")
            return 1
        if args.export:
            export_arrays(root, Path(SPLITS_CSV), Path(CLASS_MAPPING_JSON), PROCESSED_ROOT)
    except PreparationError as e:
        print(f"\nÉCHEC : {e}")
        return 1
    print("\nOK : dataset prêt.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
