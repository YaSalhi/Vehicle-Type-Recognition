"""Assemble le rapport final à partir des chapitres.

Utilisation (depuis la racine du projet) :
    python scripts/build_report.py            # Markdown, DOCX et, si Word est installé, PDF
    python scripts/build_report.py --no-pdf   # sans PDF

Entrées :
- report/front/metadata.yaml : page de titre ;
- report/front/resume.md : résumé et abstract ;
- report/chapters/NN_*/*.md : chapitres 1 à 7, chacun avec sa liste « ## Références du chapitre ».

Sorties :
- report/bibliography/references.md : bibliographie commune ;
- report/final/rapport_final.md, rapport_final.docx, rapport_final.pdf.

Traitements :
1. Les références de chaque chapitre sont fusionnées en une bibliographie commune, numérotée
   dans l'ordre de première citation. Une même référence (même DOI ou même titre) garde un seul
   numéro. Les citations [n], [n, m] et [n, section x] du texte sont renumérotées. Un crochet
   n'est traité comme une citation que si tous ses nombres désignent une référence du chapitre :
   « [0, 1] » (un intervalle) n'est pas modifié.
2. L'encadré de travail placé sous le titre de chaque chapitre (rédaction, statut) est retiré.
3. Le texte alternatif des images est vidé : chaque figure a déjà sa légende en gras sous l'image.
4. Le DOCX utilise un document de référence dérivé de celui de pandoc : texte en français
   justifié, saut de page avant chaque titre de niveau 1, tableaux bordés, numéros de page.
5. Le PDF est produit par Microsoft Word (Windows), qui met aussi à jour la table des matières.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
CHAPTERS = REPORT / "chapters"
FRONT = REPORT / "front"
FINAL = REPORT / "final"
BIBLIOGRAPHY = REPORT / "bibliography" / "references.md"

REF_HEADING = re.compile(r"^## Références du chapitre\s*$", re.M)
REF_ITEM = re.compile(r"^\[(\d+)\]\s+(.+?)\s*$", re.M)
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)((?:,\s*[^\]\d][^\]]*)?)\](?!\()")
DOI = re.compile(r"doi:\s*(10\.\S+?)\.?$|doi\.org/(10\.\S+?)\.?$", re.I)
TITLE = re.compile(r"«\s*(.+?)\s*»|\*(.+?)\*")


# ----------------------------------------------------------------------
# Bibliographie commune
# ----------------------------------------------------------------------
def reference_key(text: str) -> str:
    """Identifiant d'une référence : son DOI, sinon son titre normalisé."""
    m = DOI.search(text)
    if m:
        return "doi:" + (m.group(1) or m.group(2)).lower()
    m = TITLE.search(text)
    title = (m.group(1) or m.group(2)) if m else text
    return "titre:" + re.sub(r"\W+", " ", title).strip().lower()


@dataclass
class Bibliography:
    keys: list[str] = field(default_factory=list)
    texts: dict[str, str] = field(default_factory=dict)

    def number(self, key: str, text: str) -> int:
        if key not in self.texts:
            self.keys.append(key)
            self.texts[key] = text
        return self.keys.index(key) + 1

    def markdown(self) -> str:
        return "\n\n".join(f"[{i}] {self.texts[k]}" for i, k in enumerate(self.keys, 1))


def split_references(text: str) -> tuple[str, dict[int, str]]:
    """Sépare le corps du chapitre et sa liste de références {numéro local: texte}."""
    m = REF_HEADING.search(text)
    if not m:
        return text, {}
    refs = {int(n): t for n, t in REF_ITEM.findall(text[m.end():])}
    return text[:m.start()].rstrip() + "\n", refs


def renumber(body: str, refs: dict[int, str], bib: Bibliography) -> str:
    """Remplace les numéros locaux des citations par les numéros de la bibliographie commune."""
    local_to_global: dict[int, int] = {}

    def global_number(n: int) -> int:
        if n not in local_to_global:
            local_to_global[n] = bib.number(reference_key(refs[n]), refs[n])
        return local_to_global[n]

    def replace(m: re.Match) -> str:
        numbers = [int(x) for x in m.group(1).split(",")]
        if not refs or not all(n in refs for n in numbers):
            return m.group(0)  # intervalle, coordonnées… : pas une citation
        return "[" + ", ".join(str(global_number(n)) for n in numbers) + m.group(2) + "]"

    # Les blocs de code et les formules ne contiennent pas de citations.
    parts = re.split(r"(```.*?```|\$\$.*?\$\$)", body, flags=re.S)
    body = "".join(p if i % 2 else CITATION.sub(replace, p) for i, p in enumerate(parts))
    for n in sorted(set(refs) - set(local_to_global)):  # référence listée mais non citée
        global_number(n)
    return body


# ----------------------------------------------------------------------
# Nettoyage des chapitres
# ----------------------------------------------------------------------
def clean_chapter(body: str) -> str:
    lines = body.splitlines()
    # encadré de travail sous le titre : lignes « > ... » juste après le titre de niveau 1
    if lines and lines[0].startswith("# "):
        i = 1
        while i < len(lines) and (not lines[i].strip() or lines[i].startswith(">")):
            i += 1
        lines = [lines[0], ""] + lines[i:]
    body = "\n".join(lines)
    body = re.sub(r"!\[[^\]]*\]\(\.\./\.\./figures/", "![](../figures/", body)
    return body.strip() + "\n"


# ----------------------------------------------------------------------
# Page de titre
# ----------------------------------------------------------------------
def read_metadata(path: Path) -> dict:
    """Lecture d'un YAML simple (clés à valeur unique ou listes « - »), sans dépendance."""
    data: dict = {}
    key = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split(" #")[0].rstrip() if not raw.lstrip().startswith("#") else ""
        if not line.strip():
            continue
        if line.lstrip().startswith("- ") and key:
            data.setdefault(key, [])
            data[key].append(line.lstrip()[2:].strip().strip('"'))
        elif ":" in line:
            key, value = line.split(":", 1)
            key, value = key.strip(), value.strip().strip('"')
            data[key] = value if value else []
    return data


PAGE_BREAK = '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```'
TOC = """```{=openxml}
<w:p><w:pPr><w:pStyle w:val="TOCHeading"/></w:pPr><w:r><w:t>Table des matières</w:t></w:r></w:p>
<w:p><w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r><w:r><w:instrText xml:space="preserve"> TOC \\o "1-2" \\h \\z \\u </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>Table des matières : ouvrir le document dans Word et mettre à jour les champs (F9).</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>
```"""


def title_page(meta: dict) -> str:
    def styled(style: str, text: str) -> str:
        return f'::: {{custom-style="{style}"}}\n{text}\n:::\n'

    authors = meta.get("author", [])
    authors = authors if isinstance(authors, list) else [authors]
    parts = [
        styled("Subtitle", meta.get("institution", "")),
        "\n&nbsp;\n",
        styled("Title", meta["title"]),
        styled("Subtitle", meta.get("subtitle", "")),
        "\n&nbsp;\n",
        styled("Author", "Réalisé par : " + ", ".join(authors)),
        styled("Author", "Encadré par : " + meta.get("supervisor", "")),
        "\n&nbsp;\n",
        styled("Date", f"Année universitaire {meta.get('academic_year', '')} — {meta.get('date', '')}"),
    ]
    return "\n".join(parts)


# ----------------------------------------------------------------------
# Document de référence Word
# ----------------------------------------------------------------------
FOOTER = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>1</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>"""


def _style_block(styles: str, style_id: str) -> tuple[int, int]:
    m = re.search(r'<w:style [^>]*w:styleId="' + style_id + r'".*?</w:style>', styles, re.S)
    if not m:
        raise RuntimeError(f"Style {style_id} absent du document de référence")
    return m.start(), m.end()


def _add_to_ppr(styles: str, style_id: str, xml: str) -> str:
    start, end = _style_block(styles, style_id)
    block = styles[start:end]
    block = block.replace("<w:pPr>", "<w:pPr>" + xml, 1) if "<w:pPr>" in block else \
        block.replace("</w:style>", f"<w:pPr>{xml}</w:pPr></w:style>")
    return styles[:start] + block + styles[end:]


def build_reference_docx(pandoc: str, out: Path) -> None:
    raw = out.with_suffix(".raw.docx")
    subprocess.run([pandoc, "-o", str(raw), "--print-default-data-file", "reference.docx"], check=True)
    with zipfile.ZipFile(raw) as zin:
        files = {name: zin.read(name) for name in zin.namelist()}
    raw.unlink()

    styles = files["word/styles.xml"].decode("utf-8")
    styles = styles.replace('w:lang w:val="en-US"', 'w:lang w:val="fr-FR"')
    styles = re.sub(r'(<w:rPrDefault>.*?)<w:sz w:val="24" />\s*<w:szCs w:val="24" />',
                    r'\1<w:sz w:val="22" /><w:szCs w:val="22" />', styles, count=1, flags=re.S)
    styles = _add_to_ppr(styles, "Heading1", "<w:pageBreakBefore />")
    for style_id in ("BodyText", "FirstParagraph"):
        try:
            styles = _add_to_ppr(styles, style_id, '<w:jc w:val="both" />')
        except RuntimeError:
            pass
    styles = _add_to_ppr(styles, "Compact", '<w:jc w:val="left" />')  # cellules des tableaux et listes serrées
    start, end = _style_block(styles, "Table")
    block = styles[start:end].replace(
        "<w:tblPr>",
        '<w:tblPr><w:tblBorders><w:top w:val="single" w:sz="8" w:space="0" w:color="404040"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="404040"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="A0A0A0"/></w:tblBorders>', 1)
    styles = styles[:start] + block + styles[end:]
    styles = styles.replace(
        "</w:styles>",
        '<w:style w:type="paragraph" w:customStyle="1" w:styleId="Bibliographie"><w:name w:val="Bibliographie"/>'
        '<w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:before="0" w:after="160"/>'
        '<w:ind w:left="397" w:hanging="397"/><w:jc w:val="left"/></w:pPr></w:style></w:styles>')
    files["word/styles.xml"] = styles.encode("utf-8")

    # numéro de page centré en pied de page
    files["word/footer1.xml"] = FOOTER.encode("utf-8")
    rels = files["word/_rels/document.xml.rels"].decode("utf-8")
    rels = rels.replace("</Relationships>",
                        '<Relationship Id="rIdVtrFooter" Type="http://schemas.openxmlformats.org/officeDocument/'
                        '2006/relationships/footer" Target="footer1.xml"/></Relationships>')
    files["word/_rels/document.xml.rels"] = rels.encode("utf-8")
    types = files["[Content_Types].xml"].decode("utf-8")
    if "footer1.xml" not in types:
        types = types.replace("</Types>",
                              '<Override PartName="/word/footer1.xml" ContentType="application/'
                              'vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/></Types>')
    files["[Content_Types].xml"] = types.encode("utf-8")
    document = files["word/document.xml"].decode("utf-8")
    document = re.sub(r"<w:sectPr([^>]*)>",
                      r'<w:sectPr\1><w:footerReference w:type="default" r:id="rIdVtrFooter"/>', document, count=1)
    if 'xmlns:r="' not in document:
        document = document.replace(
            "<w:document ", '<w:document xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" ', 1)
    files["word/document.xml"] = document.encode("utf-8")

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in files.items():
            zout.writestr(name, data)


# ----------------------------------------------------------------------
# Assemblage et conversions
# ----------------------------------------------------------------------
def chapter_files() -> list[Path]:
    files = []
    for folder in sorted(p for p in CHAPTERS.iterdir() if p.is_dir()):
        mds = sorted(folder.glob("*.md"))
        if len(mds) != 1:
            raise SystemExit(f"{folder} doit contenir exactement un fichier .md (trouvé : {len(mds)})")
        files.append(mds[0])
    return files


def assemble() -> tuple[str, str, Bibliography]:
    """Renvoie (document pour le DOCX, document Markdown lisible, bibliographie)."""
    bib = Bibliography()
    chapters = []
    for path in chapter_files():
        body, refs = split_references(path.read_text(encoding="utf-8"))
        chapters.append(clean_chapter(renumber(body, refs, bib)))
    meta = read_metadata(FRONT / "metadata.yaml")
    resume = (FRONT / "resume.md").read_text(encoding="utf-8").strip() + "\n"
    bibliography = "# Bibliographie {.unnumbered}\n\n" + bib.markdown() + "\n"
    body = "\n\n".join(chapters) + "\n\n" + bibliography

    # bibliographie alignée à gauche dans le DOCX (justifiée, les DOI créent de grands blancs)
    docx_body = "\n\n".join(chapters) + "\n\n# Bibliographie {.unnumbered}\n\n" + \
        '::: {custom-style="Bibliographie"}\n' + bib.markdown() + "\n:::\n"
    docx_source = "\n\n".join([title_page(meta), PAGE_BREAK, resume, PAGE_BREAK, TOC, docx_body])
    authors = meta.get("author", [])
    readable = "\n\n".join([
        f"# {meta['title']} {{.unnumbered}}",
        f"**{meta.get('subtitle', '')}**\n\n{', '.join(authors)} — {meta.get('date', '')}\n\n"
        f"Établissement : {meta.get('institution', '')} · Encadrant : {meta.get('supervisor', '')}",
        resume, body])
    return docx_source, readable, bib


def pandoc_path() -> str:
    try:
        import pypandoc
    except ImportError as e:
        raise SystemExit("pypandoc_binary est nécessaire : pip install pypandoc_binary") from e
    path = Path(pypandoc.get_pandoc_path())
    exe = path.with_suffix(".exe") if sys.platform == "win32" and not path.suffix else path
    return str(exe if exe.exists() else path)


def to_docx(pandoc: str, source: str, out: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "reference.docx"
        build_reference_docx(pandoc, ref)
        src = FINAL / "_source_docx.md"
        src.write_text(source, encoding="utf-8")
        try:
            subprocess.run([pandoc, src.name, "-f", "markdown+lists_without_preceding_blankline", "-t", "docx", "-o", out.name,
                            "--reference-doc", str(ref), "--resource-path", ".", "-M", "lang=fr-FR"],
                           check=True, cwd=FINAL)
        finally:
            src.unlink(missing_ok=True)


def to_pdf(docx: Path, pdf: Path) -> bool:
    """Ouvre le DOCX dans Word, met à jour la table des matières et les champs, enregistre DOCX et PDF."""
    def quoted(path: Path) -> str:
        return str(path).replace("'", "''")

    script = f"""
$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {{
  $doc = $word.Documents.Open('{quoted(docx)}')
  foreach ($toc in $doc.TablesOfContents) {{ $toc.Update() }}
  $doc.Fields.Update() | Out-Null
  $doc.Save()
  $doc.SaveAs2('{quoted(pdf)}', 17)
  $doc.Close(0)
}} finally {{ $word.Quit() }}
"""
    for attempt in range(2):  # Word peut être encore occupé par une conversion précédente
        try:
            result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                                    capture_output=True, text=True, timeout=300)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False
        if result.returncode == 0:
            return pdf.is_file()
        time.sleep(5)
    print("PDF non produit (Word indisponible ?) :", result.stderr.strip()[:300])
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assemble le rapport final (Markdown, DOCX, PDF).")
    parser.add_argument("--no-pdf", action="store_true", help="ne pas produire le PDF (Word non requis)")
    args = parser.parse_args(argv)

    FINAL.mkdir(parents=True, exist_ok=True)
    docx_source, readable, bib = assemble()
    BIBLIOGRAPHY.parent.mkdir(parents=True, exist_ok=True)
    BIBLIOGRAPHY.write_text("# Bibliographie commune\n\n> Générée par `scripts/build_report.py` à partir des "
                            "références des chapitres. Ne pas modifier à la main : corriger les chapitres.\n\n"
                            + bib.markdown() + "\n", encoding="utf-8")
    md = FINAL / "rapport_final.md"
    md.write_text(readable, encoding="utf-8")
    print(f"{len(bib.keys)} références ; {md.relative_to(ROOT)}")

    pandoc = pandoc_path()
    docx = FINAL / "rapport_final.docx"
    to_docx(pandoc, docx_source, docx)
    print(docx.relative_to(ROOT))
    if not args.no_pdf:
        pdf = FINAL / "rapport_final.pdf"
        if to_pdf(docx, pdf):
            print(pdf.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
