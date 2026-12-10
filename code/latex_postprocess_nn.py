#!/usr/bin/env python3
"""Apply display-math patches and complete numeric citation mapping for Neural Networks."""
import argparse
import re
from pathlib import Path

from latex_postprocess import OPTIONAL_REPS, REPS

NN_PROTOCOL_REPS = [
    (r'\textbf{Protocol 1: Regime-aware OPE coverage audit.} \textbf{Input.}',
     r'\small'
     '\n'
     r'\noindent\textbf{Protocol 1: Regime-aware OPE coverage audit.}'
     '\n'
     r'\textbf{Input.}'),
    (r'\textbf{Stop rules.} Stop and report',
     r'\textit{Stop rules.} Stop and report'),
    ('Do not repair a failed level by pooling.\n\nProtocol~1 makes',
     'Do not repair a failed level by pooling.\n\\normalsize\n\nProtocol~1 makes'),
]

ROOT = Path(__file__).resolve().parents[1]

NN_APPENDIX_FIXED_TAGS = {
    'appendix-a1.tex': {'aIfixedtag': ['A1.e1', 'A1.e2']},
    'appendix-a2.tex': {'aIIfixedtag': ['A2.e1', 'A2.e2', 'A2.e3', 'A2.e4']},
    'appendix-a3.tex': {'aIIIfixedtag': [f'A3.e{i}' for i in range(1, 10)]},
    'appendix-a4.tex': {'aIVfixedtag': [f'A4.e{i}' for i in range(1, 14)]},
    'appendix-a5.tex': {'aVfixedtag': [f'A5.e{i}' for i in range(1, 6)]},
    'appendix-a6.tex': {'aVIfixedtag': [f'A6.e{i}' for i in range(1, 5)]},
}

# Complete author-year -> \cite{...} mapping for all 46 entries in refs.bib.
# Longer multi-author strings appear before shorter substrings.
NN_CITE_REPS = [
    ('(Shi et al., 2022; Uehara et al., 2023; Zhang and Jiang, 2024, 2025; Luo et al., 2026)',
     r'~\cite{shi2022,uehara2023,zhang2024,zhang2025,luo2026}'),
    ('(Shi et al., 2022; Uehara et al., 2023; Zhang and Jiang, 2024, 2025; Kwon et al., 2024; Luo et al., 2026; van der Laan and Kallus, 2025; Gan et al., 2025)',
     r'~\cite{shi2022,uehara2023,zhang2024,zhang2025,kwon2024,luo2026,vanderlaan2025,gan2025}'),
    ('(Shi 2022; Uehara 2023; Zhang--Jiang 2024/25)',
     r'~\cite{shi2022,uehara2023,zhang2024,zhang2025,luo2026}'),
    ('(Tibshirani et al., 2019; Ai and Ren, 2024; Xu et al., 2025; Correia and Louizos, 2025; Aolaritei et al., 2025; Pournaderi, 2026; Choi, 2026; Wang and Goel, 2026)',
     r'~\cite{tibshirani2019,ai2024,xu2025,correia2025,aolaritei2025,pournaderi2026,choi2026,wang2026}'),
    ('(Gibbs and Candès, 2021; Principato and Stoltz, 2025; Lade et al., 2026)',
     r'~\cite{gibbs2021,principato2025,lade2026}'),
    ('(Nezlobin and Tassy, 2025; Willetts and Harrington, 2024; Fukasawa, 2026)',
     r'~\cite{nezlobin2025,willetts2024,fukasawa2026}'),
    ('(Cartea et al., 2024; Bergault et al., 2025; Chionas et al., 2026)',
     r'~\cite{cartea2024,bergault2025,chionas2026}'),
    ('(Chevalier et al., 2024, 2025; Barucci et al., 2025)',
     r'~\cite{chevalier2024,chevalier2025,barucci2025}'),
    ('(Barber et al., 2021; Jin and Ren, 2024; Lakkaraju et al., 2017)',
     r'~\cite{barber2021,jin2024jomi,lakkaraju2017}'),
    ('(Massart, 1990; Wei and Dudley, 2012)',
     r'~\cite{massart1990,weiDudley2012}'),
    ('(Tibshirani et al., 2019; Barber et al., 2023)',
     r'~\cite{tibshirani2019,barber2023}'),
    ('(Vovk et al., 2005; Lei et al., 2018)',
     r'~\cite{vovk2005,lei2018}'),
    ('(Tibshirani et al., 2019)', r'~\cite{tibshirani2019}'),
    ('following Tibshirani et al., 2019,', r'following Tibshirani et al.~\cite{tibshirani2019},'),
    ('(Barber et al., 2023)', r'~\cite{barber2023}'),
    ('(Zhu and Lu, 2026)', r'~\cite{zhu2026}'),
    ('(Su et al., 2026)', r'~\cite{su2026}'),
    ('(Bates et al., 2021)', r'~\cite{bates2021}'),
    ('(Jin and Ren, 2024)', r'~\cite{jin2024jomi}'),
    ('(Akgül et al., 2025)', r'~\cite{akgul2025}'),
    ('(Akg\\"ul et al., 2025)', r'~\cite{akgul2025}'),
    ('(Lakkaraju et al., 2017)', r'~\cite{lakkaraju2017}'),
    ('(Kleinberg et al., 2018)', r'~\cite{kleinberg2018}'),
    # Narrative (in-sentence) citations: keep author name + ~\cite{key} for numeric elsarticle-num.
    ('Barber et al. (2023)', r'Barber et al.~\cite{barber2023}'),
    ('Barber et al. (2021)', r'Barber et al.~\cite{barber2021}'),
    ('Bundi (2026)', r'Bundi~\cite{bundi2026}'),
    ('Anchuri (2026)', r'Anchuri~\cite{anchuri2026}'),
    ('Heimbach et al. (2022)', r'Heimbach et al.~\cite{heimbach2022}'),
    ('Amini and Feinstein (2026)', r'Amini and Feinstein~\cite{amini2026}'),
    ('Cha et al. (2026)', r'Cha et al.~\cite{cha2026}'),
]


def clean_escapes(s):
    for a, b in ((r'\\%', r'\%'), (r'\\_', r'\_'), (r'\\&', r'\&'),
                 (r'\\#', r'\#'), (r'\\$', r'\$'), (r'\\{', r'\{'),
                 (r'\\}', r'\}')):
        s = s.replace(a, b)
    # Remove any accidental space right before ~\cite
    s = re.sub(r' +~\\cite\{', r'~\\cite{', s)
    return s


NN_HEADER_REPS = {
    'B0 cov. [95\\% Wilson]': r'\makecell{B0 cov.\\(95\% Wilson)}',
    'B1 cov. [95\\% Wilson]': r'\makecell{B1 cov.\\(95\% Wilson)}',
    'Gate overall': r'\makecell{Gate\\overall}',
    'Gate B0': r'\makecell{Gate\\B0}',
    'Gate B1': r'\makecell{Gate\\B1}',
    'Marginal B1': r'\makecell{Marginal\\B1}',
    'Scalar B1': r'\makecell{Scalar\\B1}',
    'BS B1': r'\makecell{BS\\B1}',
    'CG B0': r'\makecell{CG\\B0}',
    'CG B1': r'\makecell{CG\\B1}',
    'CG Width': r'\makecell{CG\\Width}',
    'CG/Scalar': r'\makecell{CG/\\Scalar}',
    'CG/BS': r'\makecell{CG/\\BS}',
    'Random AUC': r'\makecell{Random\\AUC}',
    'overall width ratio': r'\makecell{overall\\width ratio}',
    'rebal gain (SE)': r'\makecell{rebal gain\\(SE)}',
    'taxonomy hold / rebal': r'\makecell{taxonomy\\hold / rebal}',
    'open-only cov. (SE)': r'\makecell{open-only cov.\\(SE)}',
    'cross-event cov. (SE)': r'\makecell{cross-event cov.\\(SE)}',
    'width ratio': r'\makecell{width\\ratio}',
    'Identified cov.': r'\makecell{Identified\\cov.}',
    'Identified width': r'\makecell{Identified\\width}',
    'Identified MAE': r'\makecell{Identified\\MAE}',
    'Naive cov.': r'\makecell{Naive\\cov.}',
    'Naive width': r'\makecell{Naive\\width}',
    'Naive MAE': r'\makecell{Naive\\MAE}',
    'Cost (subtracted)': r'\makecell{Cost\\(subtracted)}',
    'Test symbols': r'\makecell{Test\\symbols}',
    'Cal n (episodes)': r'\makecell{Cal n\\(episodes)}',
    'Cal SPY/NVDA/TSLA': r'\makecell{Cal\\SPY/NVDA/TSLA}',
    'Cal h min/med/max': r'\makecell{Cal h\\min/med/max}',
    'Wide B0/B1': r'\makecell{Wide\\B0/B1}',
    'Narrow B0/B1': r'\makecell{Narrow\\B0/B1}',
    '$\\tau$-stratified cov. (SE)': r'\makecell{$\tau$-stratified\\cov. (SE)}',
    'Naive global 90\\% cov. [95\\% CI]': r'\makecell{Naive global 90\%\\cov. (95\% CI)}',
}


def normalize_nn_table(name, text):
    text = text.replace(r'\begin{table}[!ht]', r'\begingroup')
    text = text.replace(r'\end{table}', r'\endgroup')
    text = text.replace(r'\caption{', r'\captionof{table}{')
    text = text.replace(r'\footnotesize', r'\scriptsize').replace(r'\small', r'\scriptsize')
    text = text.replace(r'\begin{adjustbox}{max width=\linewidth}', '')
    text = text.replace(r'\end{adjustbox}', '')
    text = text.replace(r'\centering', '\\centering\n\\setlength{\\tabcolsep}{4pt}', 1)
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if index > 0 and lines[index - 1].strip() == r'\toprule':
            for old, new in NN_HEADER_REPS.items():
                line = line.replace(old, new)
            lines[index] = line
    text = '\n'.join(lines) + '\n'
    if name in {'table16.tex', 'table18.tex'}:
        text = re.sub(
            r'(?<![\d.])(\d\.\d{4}) (\[\d\.\d{4}, \d\.\d{4}\])',
            lambda m: r'\makecell{' + m.group(1) + r'\\\relax' + m.group(2) + '}',
            text,
        )
    if name == 'table4.tex':
        for old in ['cost\\_only / clear\\_gain', 'clear\\_gain / clear\\_gain']:
            text = text.replace(old, '\\makecell{' + old.replace(' / ', ' /\\\\') + '}')
        for score in ['studentized', 'CQR']:
            old = f'Wide 81$\\to$2, {score} (marginal $\\to$ union)'
            new = '\\makecell[l]{Wide 81$\\to$2, ' + score + '\\\\(marginal $\\to$ union)}'
            text = text.replace(old, new)
        text = text.replace('Coverage dominance (union $\\ge$ marginal)',
                            '\\makecell[l]{Coverage dominance\\\\(union $\\ge$ marginal)}')
    if name == 'table12.tex':
        lines = []
        for line in text.splitlines():
            if 'Notes - ' in line:
                prefix, rest = line.split('Notes - ', 1)
                suffix = '}\\end{minipage}\\par'
                core = rest.removesuffix(suffix)
                items = core.split(' - ')
                line = (prefix + r'\textbf{Notes.}\begin{itemize}'
                        + ''.join(r'\item ' + item for item in items)
                        + r'\end{itemize}' + suffix)
            lines.append(line)
        text = '\n'.join(lines) + '\n'
    if name == 'table11.tex':
        text = text.replace('Notes. ', r'\textbf{Estimation and benchmarks.} ', 1)
        for anchor, heading in [
            ('Freeze durations are measured', 'Freeze durations and scale'),
            ('In Panel B, gap/', 'Benchmark interpretation'),
            ('The observation map $h$ is not independently', 'Observation-map scope'),
        ]:
            if '\\textbf{' + heading + '.}' not in text:
                text = text.replace(anchor, '\\par\\medskip\\textbf{' + heading + '.} ' + anchor, 1)
        # The Markdown source already opens this run-in paragraph with the phrase
        # "Calibration summary."; consume it so the bold run-in heading is not
        # duplicated in the rendered table (v1.3 Scope 3C-1 MAJOR-2).
        text = text.replace(
            'Calibration summary. The simulator',
            r'\par\medskip\textbf{Calibration summary.} The simulator',
            1,
        )
    # Every Panel heading gets explicit vertical space.  On the v1.3 supplement the
    # heading sat 0.96-1.20 pt below the preceding note line (normal body leading is
    # 2.40 pt), so a centred heading read as a continuation of the note above it
    # (Scope 3C-1 MAJOR-1 and its root cause MINOR-1).  Any \vspace{...em} the
    # converter already emits before a heading is consumed so the spacing is uniform.
    if r'\par\medskip\textbf{Panel ' not in text:
        text = re.sub(
            r'(?:\\vspace\{[0-9.]+em\}\n)?\\par\\textbf\{(Panel [A-Z]\.)',
            r'\\par\\medskip\\textbf{\1',
            text,
        )
    # Keep each table caption + first tabular and each subsequent Panel heading + its tabular
    # together in unbreakable minipages so no caption or panel heading can orphan at page bottom.
    if r'\begin{minipage}{\linewidth}\centering' not in text:
        text = re.sub(
            r'(\\captionof\{table\}\{.*?\\end\{tabular\})',
            r'\\par\\noindent\\begin{minipage}{\\linewidth}\\centering\n\1\n\\end{minipage}\\par',
            text,
            count=1,
            flags=re.S,
        )
        # Wrap any subsequent Panel heading + its tabular (outside the already-wrapped first minipage).
        marker = '\\end{tabular}\n\\end{minipage}\\par'
        idx = text.find(marker)
        if idx != -1:
            head, tail = text[: idx + len(marker)], text[idx + len(marker) :]
            tail = re.sub(
                r'(\\par\\medskip\\textbf\{Panel [A-Z]\..*?\\end\{tabular\})',
                r'\\par\\noindent\\begin{minipage}{\\linewidth}\\centering\n\1\n\\end{minipage}\\par',
                tail,
                flags=re.S,
            )
            text = head + tail
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--dir', default=str(ROOT / 'paper/latex/nn'))
    args = ap.parse_args()
    out = Path(args.dir)
    p = out / 'body.tex'
    s = p.read_text()

    for a, b in REPS + NN_PROTOCOL_REPS:
        if a in s:
            s = s.replace(a, b)
        elif b in s:
            continue
        else:
            raise SystemExit('postprocess-nn: expected block not found: ' + a[:60])

    for a, b in OPTIONAL_REPS:
        s = s.replace(a, b)

    # Also protect non-ASCII Candès / Akgül if present in body.tex
    s = s.replace('Candès', r"Cand\`es")
    for a, b in NN_CITE_REPS:
        a_alt = a.replace('Candès', r"Cand\`es")
        s = s.replace(a_alt, b)
        s = s.replace(a, b)

    s = s.replace(r'\citet{', r'\cite{').replace(r'\citep{', r'\cite{')
    s = clean_escapes(s)

    # Verify zero unmapped parenthetical (Author..., 19xx/20xx) citations remain.
    raw_cites = re.findall(r'\([A-Z][A-Za-z\-]+(?: et al\.)?(?: and [A-Z][A-Za-z\-]+)?,\s*(?:19|20)\d{2}[^)]*\)', s)
    if raw_cites:
        raise SystemExit(f'postprocess-nn: unmapped raw citations in body.tex: {raw_cites}')

    p.write_text(s)

    # Postprocess appendices and tables cleanly for elsarticle-num.
    for tex in list(out.glob('appendix-*.tex')) + list((out / 'tables').glob('*.tex')):
        txt = tex.read_text()
        if tex.name.startswith(('appendix-a', 'appendix-b')):
            txt = re.sub(r'\\paragraph\{([^{}]*?)\.\}', r'\\paragraph{\1}', txt)
        if tex.name in NN_APPENDIX_FIXED_TAGS:
            for command, tags in NN_APPENDIX_FIXED_TAGS[tex.name].items():
                matches = list(re.finditer(r'\\' + command + r'\{([^}]+)\}', txt))
                if len(matches) != len(tags):
                    raise SystemExit(f'{tex.name}: expected {len(tags)} fixed tags, found {len(matches)}')
                for match, tag in zip(matches, tags):
                    if match.group(1) != tag:
                        txt = txt.replace(match.group(0), '\\' + command + '{' + tag + '}', 1)
        if tex.parent.name == 'tables' and tex.name != 'table-positioning.tex':
            txt = normalize_nn_table(tex.name, txt)
        txt = txt.replace(r'\citealp{', r'\cite{').replace(r'\citet{', r'\cite{').replace(r'\citep{', r'\cite{')
        txt = clean_escapes(txt)
        tex.write_text(txt)

    # Verify bibliography coverage (all refs.bib keys cited in main body.tex).
    bib_keys = set(re.findall(r'(?m)^@\w+\{([^,\s]+),', (out / 'refs.bib').read_text()))
    cited_main = set()
    for m in re.findall(r'\\cite\{([^}]+)\}', s):
        for k in m.split(','):
            cited_main.add(k.strip())
    missing_from_bib = cited_main - bib_keys
    uncited_in_main = bib_keys - cited_main
    if missing_from_bib:
        raise SystemExit(f'postprocess-nn: cited keys missing from refs.bib: {sorted(missing_from_bib)}')
    print(f'postprocessed {p}: cited_main={len(cited_main)}/{len(bib_keys)}, uncited_in_main={sorted(uncited_in_main)}')


if __name__ == '__main__':
    main()
