#!/usr/bin/env python3
"""Convert the Neural Networks (Elsevier) Markdown draft to LaTeX fragments.

Reads ``paper/main-nn.md`` and ``paper/tables/table*-*.md`` and writes
``abstract.tex``, ``body.tex``, and ``tables/tableN.tex`` into
``paper/latex/nn/``. Historical TNNLS and SCIS sources/files are untouched.
Run ``code/latex_postprocess_nn.py`` afterwards.
"""
import argparse
import re
from pathlib import Path

from latex_convert import ROOT, convert_table_file, fix_notation, inline

FIG_WIDTHS = {
    '0': r'0.92\linewidth',
    '3': r'0.78\linewidth',
    '4': r'0.78\linewidth',
    '5': r'0.78\linewidth',
    '6': r'0.78\linewidth',
    '7': r'0.78\linewidth',
    '8': r'0.96\linewidth',
    '9': r'0.96\linewidth',
}

NBSP_RE = re.compile(
    r'\b(Section|Sections|Theorem|Theorems|Proposition|Propositions|Algorithm|Appendix|Table|Tables|Figure|Figures|Lemma|Corollary|Cor\.|Remark|Protocol|Panel|Panels|branch)'
    r'\\textasciitilde\{\}'
)


def inline_nn(s):
    """Wrap latex_convert.inline with *italic* support and cross-ref nonbreaking spaces."""
    # Protect **bold** before converting single *italic* spans.
    text = inline(s)
    text = re.sub(r'(?<!\*)\*(?!\*)([^*\n]+?)(?<!\*)\*(?!\*)', r'\\emph{\1}', text)
    text = NBSP_RE.sub(r'\1~', text)
    return text


def build_single_col_tabular(lines):
    """Build a clean single-column booktabs tabular with proportional p-columns."""
    rows = []
    aligns = []
    for line in lines:
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if all(re.fullmatch(r':?-{2,}:?', c) for c in cells):
            for c in cells:
                if c.startswith(':') and c.endswith(':'):
                    aligns.append('c')
                elif c.endswith(':'):
                    aligns.append('r')
                else:
                    aligns.append('l')
            continue
        rows.append(cells)
    ncol = max(len(r) for r in rows)
    aligns += ['l'] * (ncol - len(aligns))
    body = []
    for i, r in enumerate(rows):
        r += [''] * (ncol - len(r))
        # Insert subtle visual rule between benchmark blocks in multi-benchmark Table 5.
        if i > 1 and ncol == 8 and r[0] != rows[i - 1][0]:
            body.append(r'\midrule')
        body.append(' & '.join(inline_nn(c) for c in r) + r' \\')
        if i == 0:
            body.append(r'\midrule')

    # Numeric tables (e.g. Tables 3 and 5 with right-aligned columns) fit naturally in adjustbox.
    if sum(1 for a in aligns if a == 'r') >= 2:
        colspec = ''.join(aligns)
        return (
            r'\begin{adjustbox}{max width=\linewidth}' + '\n'
            + r'\begin{tabular}{@{}' + colspec + r'@{}}' + '\n'
            + r'\toprule' + '\n' + '\n'.join(body) + '\n'
            + r'\bottomrule' + '\n' + r'\end{tabular}' + '\n'
            + r'\end{adjustbox}'
        )

    # Prose tables (Tables 1, 2, 4): proportional p-columns spanning single-column \linewidth.
    clean = re.compile(r'\\[a-zA-Z]+|[${}~^_]')
    strips = [max(len(clean.sub('', c)) for c in col) + 2 for col in zip(*rows)]
    total = sum(strips)
    budget = 0.94 - 0.015 * (ncol - 1)
    fr = [max(0.14, budget * w / total) for w in strips]
    s = sum(fr)
    fr = [round(f * budget / s, 3) for f in fr]
    flush = {'l': r'\raggedright', 'r': r'\raggedleft', 'c': r'\centering'}
    cols = r'@{\hspace{0.6em}}'.join(
        '>{' + flush[a] + r'\arraybackslash}p{' + f'{f:.3f}' + r'\linewidth}'
        for a, f in zip(aligns, fr)
    )
    return (
        r'\begin{tabular}{@{}' + cols + r'@{}}' + '\n'
        + r'\toprule' + '\n' + '\n'.join(body) + '\n'
        + r'\bottomrule' + '\n' + r'\end{tabular}'
    )


def parse_body_nn(md, figure_root):
    """Parse main-nn.md into (abstract_text, body_lines), keeping §9 in main text."""
    body = md.split('## Abstract', 1)[1].split('## Open items', 1)[0]
    body = re.sub(r'\s*\[AUDIT: [^\]]+\]', '', body)
    abstract = body.split('---', 1)[0].strip()
    rest = body.split('---', 1)[1]
    lines = rest.splitlines()
    out = []
    i = 0
    n = len(lines)
    float_table_count = 0
    alg_box_count = 0

    def flush_para(buf, trailing_blank=True):
        if not buf:
            return
        para = ' '.join(x.strip() for x in buf).strip()
        if para:
            out.append(inline_nn(para))
            if trailing_blank:
                out.append('')

    while i < n:
        line = lines[i]
        s = line.strip()
        if not s or s == '---':
            i += 1
            continue

        if s.startswith('## '):
            title = re.sub(r'^\d+\s+', '', s[3:].strip())
            sec_label = {
                'Introduction': 'sec:intro',
                'General setting and estimand': 'sec:setting',
                'Identification': 'sec:identification',
                'Estimation and coverage': 'sec:estimation',
                'Impossibility boundaries': 'sec:impossibility',
                'Impossibility boundaries and conformal-gated neural recovery': 'sec:impossibility',
                'Experimental design': 'sec:experiments',
                'Results': 'sec:results',
                'Discussion and limitations': 'sec:discussion',
                'Related work': 'sec:related',
                'Conclusion': 'sec:conclusion',
            }.get(title, '')
            out.append(r'\section{' + inline_nn(title) + '}' + (r'\label{' + sec_label + '}' if sec_label else ''))
            out.append('')
            i += 1
            continue

        if s.startswith('### '):
            title = re.sub(r'^\d+(\.\d+)?\s+', '', s[4:].strip())
            rendered = inline_nn(title)
            rendered = re.sub(r'\$([^$]+)\$', lambda m: r'\texorpdfstring{$' + m.group(1) + '$}{' + m.group(1) + '}', rendered)
            out.append(r'\subsection{' + rendered + '}')
            out.append('')
            i += 1
            continue

        if s.startswith('[Figure'):
            buf = [line]
            while ']' not in '\n'.join(buf) or buf[-1].strip().endswith('about here:'):
                i += 1
                if i >= n:
                    break
                buf.append(lines[i])
            block = ' '.join(x.strip() for x in buf)
            m = re.match(r'\[Figure (\d+) about here:\s*`([^`]+)`\.\s*Caption:\s*(.*)\]$', block, re.S)
            if not m:
                raise SystemExit('bad figure block: ' + block[:200])
            fnum, fpath, cap = m.groups()
            fname = Path(fpath).name
            fwidth = FIG_WIDTHS.get(fnum, r'0.78\linewidth')
            out += [
                r'\begin{figure}[!ht]',
                r'\centering',
                r'\includegraphics[width=' + fwidth + ']{' + figure_root.rstrip('/') + '/' + fname + '}',
                r'\caption{' + inline_nn(cap.strip()) + '}',
                r'\label{fig:' + fnum + '}',
                r'\end{figure}',
                '',
            ]
            i += 1
            continue

        # Framed Algorithm block: **Algorithm 1 <Title>** followed by numbered list.
        ma = re.match(r'^\*\*Algorithm (\d+)\s+(.+)\*\*$', s)
        if ma:
            anum, atitle = ma.group(1), ma.group(2).strip()
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j < n and re.match(r'^\d+\.\s+', lines[j].strip()):
                items = []
                while j < n:
                    while j < n and not lines[j].strip():
                        j += 1
                    if j >= n or not re.match(r'^\s*\d+\.\s+', lines[j].strip()):
                        break
                    item = re.sub(r'^\s*\d+\.\s+', '', lines[j])
                    k = j + 1
                    while k < n and lines[k].strip() and not re.match(r'^\s*\d+\.\s+', lines[k]) and not lines[k].strip().startswith(('##', '|', '[', '$$')):
                        item += ' ' + lines[k].strip()
                        k += 1
                    items.append(inline_nn(item))
                    j = k
                alg_box_count += 1
                out += [
                    r'\begin{figure}[!ht]',
                    r'\noindent\rule{\linewidth}{0.8pt}\par\vspace{2pt}',
                    r'{\raggedright\noindent\textbf{Algorithm~' + anum + ': ' + inline_nn(atitle) + r'}\par}\vspace{2pt}',
                    r'\noindent\rule{\linewidth}{0.4pt}\par\vspace{2pt}',
                    r'\small',
                    r'\begin{enumerate}\setlength{\itemsep}{2pt}\setlength{\parskip}{0pt}',
                ]
                for it in items:
                    out.append(r'\item ' + it)
                out += [
                    r'\end{enumerate}',
                    r'\vspace{1pt}\noindent\rule{\linewidth}{0.8pt}',
                    r'\end{figure}',
                    '',
                ]
                i = j
                continue

        # Floating main-text tables: **Table N <Title>** followed by pipe table.
        mt = re.match(r'^\*\*Table (\d+)\s+(.+)\*\*$', s)
        if mt:
            tnum, ttitle = mt.group(1), mt.group(2).strip()
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j < n and lines[j].strip().startswith('|'):
                tbuf = []
                while j < n and lines[j].strip().startswith('|'):
                    tbuf.append(lines[j])
                    j += 1
                float_table_count += 1
                out += [
                    r'\begin{table}[!ht]',
                    r'\centering',
                    r'\footnotesize',
                    r'\caption{' + inline_nn(ttitle) + '}',
                    r'\label{tab:' + tnum + '}',
                    build_single_col_tabular(tbuf),
                ]
                # Keep Table 3's Notes paragraph attached inside the float.
                if tnum == '3':
                    k = j
                    while k < n and not lines[k].strip():
                        k += 1
                    if k < n and lines[k].strip().startswith('Here 95% denotes'):
                        nbuf = []
                        while k < n and lines[k].strip():
                            nbuf.append(lines[k].strip())
                            k += 1
                        note_txt = ' '.join(nbuf).replace("Here 95% denotes", "95% denotes", 1)
                        out.append(r'\vspace{4pt}')
                        out.append(
                            r'\par\noindent\begin{minipage}{\linewidth}\raggedright\footnotesize'
                            r'\textbf{Notes.} ' + inline_nn(note_txt) + r'\end{minipage}'
                        )
                        j = k
                    else:
                        raise SystemExit('NN converter expected Table 3 notes paragraph immediately after Table 3')
                if tnum == '5':
                    out.append(r'\vspace{4pt}')
                    out.append(
                        r'\par\noindent\begin{minipage}{\linewidth}\raggedright\footnotesize'
                        r'\textbf{Notes.} Nominal coverage is $0.90$ ($\alpha=0.10$); primary gate budget '
                        r'$\alpha_{\mathrm{gate}}=0.02$; entries are means over five neural training seeds on the fixed test split. '
                        r'$B_0$ and $B_1$ denote non-target and target (rare/high-stress) post-decision branches; '
                        r'\texttt{Scalar} denotes \texttt{Scalar-Branch-Union}; \texttt{BS} denotes \texttt{BS-NCQR-Union}; '
                        r'Gate ($B_0$ / $B_1$) is the fraction of test points where \texttt{CG-BAN-COPE} activates the branch-$1$ union. '
                        r'Full descriptive repeated-fit 95\% Wilson intervals and \texttt{AMM Narrow} appear in Appendix Table~B15.'
                        r'\end{minipage}'
                    )
                out += [r'\end{table}', '']
                i = j
                continue

        if s.startswith('$$'):
            buf = [line]
            if s == '$$':
                i += 1
                while i < n and lines[i].strip() != '$$':
                    buf.append(lines[i])
                    i += 1
                buf.append(lines[i] if i < n else '$$')
            block = '\n'.join(buf).strip()
            block = block[2:-2] if block.startswith('$$') and block.endswith('$$') else block
            # CRITICAL #1 fix: do NOT emit blank lines around \[...\] inside a paragraph.
            if out and out[-1] == '':
                prev_nonempty = next((x for x in reversed(out) if x != ''), '')
                if prev_nonempty and not prev_nonempty.startswith((r'\section', r'\subsection', r'\end{', r'\begin{')):
                    out.pop()
            out += [r'\[', block.strip(), r'\]']
            # Only start a new paragraph after \] when the Markdown source has a blank line next.
            next_is_blank = (i + 1 >= n) or (not lines[i + 1].strip())
            if next_is_blank:
                out.append('')
            i += 1
            continue

        if s.startswith('|'):
            tbuf = []
            while i < n and lines[i].strip().startswith('|'):
                tbuf.append(lines[i])
                i += 1
            out.append(build_single_col_tabular(tbuf))
            out.append('')
            continue

        if re.match(r'^[-*]\s+', s):
            out.append(r'\begin{itemize}')
            while i < n and re.match(r'^\s*[-*]\s+', lines[i].strip()):
                item = re.sub(r'^\s*[-*]\s+', '', lines[i])
                j = i + 1
                while j < n and lines[j].strip() and not re.match(r'^\s*[-*]\s+', lines[j]) and not lines[j].strip().startswith(('##', '|', '[', '$$')):
                    item += ' ' + lines[j].strip()
                    j += 1
                out.append(r'\item ' + inline_nn(item))
                i = j
            out.append(r'\end{itemize}')
            out.append('')
            continue

        if re.match(r'^\d+\.\s+', s):
            out.append(r'\begin{enumerate}')
            while i < n:
                while i < n and not lines[i].strip():
                    i += 1
                if i >= n or not re.match(r'^\s*\d+\.\s+', lines[i].strip()):
                    break
                item = re.sub(r'^\s*\d+\.\s+', '', lines[i])
                j = i + 1
                while j < n and lines[j].strip() and not re.match(r'^\s*\d+\.\s+', lines[j]) and not lines[j].strip().startswith(('##', '|', '[', '$$')):
                    item += ' ' + lines[j].strip()
                    j += 1
                out.append(r'\item ' + inline_nn(item))
                i = j
            out.append(r'\end{enumerate}')
            out.append('')
            continue

        buf = [line]
        i += 1
        while i < n:
            t = lines[i].strip()
            if (
                not t
                or t == '---'
                or t.startswith(('## ', '### ', '[Figure', '[Table', '$$', '|'))
                or re.match(r'^([-*]|\d+\.)\s+', t)
                or re.match(r'^\*\*Table \d+\s+', t)
                or re.match(r'^\*\*Algorithm \d+\s+', t)
            ):
                break
            buf.append(lines[i])
            i += 1
        next_is_display_math = i < n and lines[i].strip().startswith('$$')
        flush_para(buf, trailing_blank=not next_is_display_math)

    if float_table_count != 5:
        raise SystemExit(f'NN converter expected 5 floating main tables (Tables 1--5), found {float_table_count}')
    if alg_box_count != 1:
        raise SystemExit(f'NN converter expected 1 Algorithm box (Algorithm 1), found {alg_box_count}')
    return abstract, out


def fix_refs_nn(text):
    """Replace main-text figure/table prose numbers with \\ref labels."""
    reps = [
        (r'Figure[ ~]9', r'Figure~\ref{fig:9}'),
        (r'Figure[ ~]8', r'Figure~\ref{fig:8}'),
        (r'Figure[ ~]7', r'Figure~\ref{fig:7}'),
        (r'Figure[ ~]6', r'Figure~\ref{fig:6}'),
        (r'Figure[ ~]5', r'Figure~\ref{fig:5}'),
        (r'Figure[ ~]4', r'Figure~\ref{fig:4}'),
        (r'Figure[ ~]3', r'Figure~\ref{fig:3}'),
        (r'Figure[ ~]1', r'Figure~\ref{fig:0}'),
        (r'Table[ ~]1', r'Table~\ref{tab:1}'),
        (r'Table[ ~]2', r'Table~\ref{tab:2}'),
        (r'Table[ ~]3', r'Table~\ref{tab:3}'),
        (r'Table[ ~]4', r'Table~\ref{tab:4}'),
        (r'Table[ ~]5', r'Table~\ref{tab:5}'),
    ]
    for pat, new in reps:
        text = re.sub(rf'(?<!Appendix )\b{pat}\b(?!\d)', lambda _m, n=new: n, text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--source', default=str(ROOT / 'paper/main-nn.md'))
    ap.add_argument('--out', default=str(ROOT / 'paper/latex/nn'))
    ap.add_argument('--figure-root', default='../../figures/nn')
    args = ap.parse_args()

    out = Path(args.out)
    (out / 'tables').mkdir(parents=True, exist_ok=True)
    md = Path(args.source).read_text()

    # Enforce repository 3--5 keyword constraint and main-nn.tex sync.
    keyword_match = re.search(r'(?m)^\*\*Keywords:\*\*\s*(.+)$', md)
    if not keyword_match:
        raise SystemExit('NN source is missing its **Keywords:** line')
    keywords = [item.strip() for item in keyword_match.group(1).split(',')]
    if not 3 <= len(keywords) <= 5 or any(not item for item in keywords):
        raise SystemExit(f'NN keywords must contain 3--5 nonempty items, got {len(keywords)}')
    main_tex = out / 'main-nn.tex'
    if main_tex.exists():
        kw_block = re.search(r'\\begin\{keyword\}(.*?)\\end\{keyword\}', main_tex.read_text(), re.S)
        if not kw_block:
            raise SystemExit('main-nn.tex missing keyword environment')
        latex_keywords = [item.strip() for item in kw_block.group(1).split(r'\sep')]
        if keywords != latex_keywords:
            raise SystemExit(f'NN source/LaTeX keyword mismatch: {keywords} vs {latex_keywords}')

    md = re.sub(r'(?m)^\*\*Keywords:\*\*.*\n?', '', md)
    md = re.sub(r'\s*\[AUDIT: [^\]]+\]', '', md)

    abstract, body = parse_body_nn(md, args.figure_root)
    (out / 'abstract.tex').write_text(inline_nn(' '.join(x.strip() for x in abstract.splitlines())) + '\n')

    body_text = fix_notation(fix_refs_nn('\n'.join(body)))
    body_text, needspace_count = re.subn(
        r'(\\textbf\{2\. Estimation-side uncertainty, predictability dependence, and calibration scope\.\})',
        r'\\needspace{3\\baselineskip}\n\1',
        body_text,
    )
    if needspace_count != 1:
        raise SystemExit(f'NN expected 1 orphan-heading anchor, found {needspace_count}')

    if '[AUDIT:' in body_text:
        raise SystemExit('AUDIT marker leaked into body.tex')
    (out / 'body.tex').write_text(body_text + '\n')

    # Convert supplement tables from paper/tables/table*-*.md
    for f in sorted((ROOT / 'paper/tables').glob('table*-*.md')):
        num = f.name.split('-', 1)[0].removeprefix('table')
        content = fix_notation(convert_table_file(f))
        if num == '6':
            content = content.replace(r'\label{tab:6}', r'\label{tab:stress-nn}')
        if num == '7':
            # Synchronize Table 7 (Appendix Table B8) section refs and Route A entries.
            patches_t7 = [
                (r'\S7.4, Table 5', r'Section~7.6, Appendix Table~B13'),
                ('branch-conditional coverage is recoverable with calibration-side branch labels via branch-union at a width cost.',
                 'branch-conditional coverage is recoverable with calibration-side branch labels via branch-union at a width cost, and \\texttt{CG-BAN-COPE} reduces width under lower-tail branch predictability while reverting safely to the $\\alpha_{\\mathrm{cal}}$-conservative union otherwise.'),
                (r'\S5.2; \S\S7.1--7.3, \S7.7; Table 4 and Appendix Tables B5, B7',
                 r'Sections~5.2--5.3, Propositions~2--3, Algorithm~1; Sections~7.1--7.5; main-text Table~5 and Appendix Tables~B5, B7, B12, B15--B17'),
                (r'Propositions 2A--2C; \S\S7.3--7.5, \S7.7',
                 r'Proposition~2(c); Sections~7.3--7.7'),
            ]
            for old, new in patches_t7:
                if old not in content:
                    raise SystemExit(f'table7 patch anchor not found: {old}')
                content = content.replace(old, new)
        if num == '9':
            if 'placebo of Table 6.' not in content:
                raise SystemExit('table9 patch anchor not found')
            content = content.replace('placebo of Table 6.', 'placebo of Appendix Table~B10.')
            content = content.replace(r'\vspace{0.5em}', r'\vspace{0.1em}')
            content = content.replace(r'\centering', r'\centering\renewcommand{\arraystretch}{0.92}', 1)
        if num == '10':
            # MINOR #28: mark raw score explicitly on Panels A and B of Appendix Table B4.
            old_pa = r'\par\textbf{Panel A. Wide policy: coverage under one perturbation magnitude per class}'
            new_pa = r'\par\textbf{Panel A. Wide policy: coverage under one perturbation magnitude per class (raw score)}'
            old_pb = r'\par\textbf{Panel B. Narrow policy}'
            new_pb = r'\par\textbf{Panel B. Narrow policy (raw score)}'
            if old_pa not in content or old_pb not in content:
                raise SystemExit('table10 Panel A/B anchor not found')
            content = content.replace(old_pa, new_pa).replace(old_pb, new_pb)
        if num == '11':
            # MAJOR #4 / #18: align Appendix Table B3 note with 1 true-S G0 baseline + 4 observable-only specs.
            old_note = (
                "both synthetic observation-map estimates are reported, and the paper's "
                "coverage experiments use the observable-only one as their main specification."
            )
            new_note = (
                "both synthetic observation-map estimates are reported; the primary L1/L2 "
                "coverage tables use the G0 true-$S$ diagnostic $h$, while Section~7.6 (Appendix "
                "Table~B13) compares that true-$S$ G0 baseline against four observable-only $h$ "
                "specifications (the latter four do not use $S_t$)."
            )
            if old_note not in content:
                raise SystemExit('table11 must-fix #1 note anchor not found')
            content = content.replace(old_note, new_note)
        if num == '15':
            # MAJOR #7 / #20: 114/138 h are total episode-window durations, not freeze durations.
            old_dur = 'The 114/138 h freeze durations are represented in every calibration fold'
            new_dur = 'The 114/138 h total episode-window durations are represented in every calibration fold'
            if old_dur not in content:
                raise SystemExit('table15 episode-window duration anchor not found')
            content = content.replace(old_dur, new_dur)
        # Single-column elsarticle tables: use \begin{table}[!ht] consistently (no 2-col table*).
        content = content.replace(r'\begin{table*}[!htbp]', r'\begin{table}[!ht]')
        content = content.replace(r'\end{table*}', r'\end{table}')
        content = content.replace(r'\begin{table}[t]', r'\begin{table}[!ht]')
        (out / 'tables' / f'table{num}.tex').write_text(content + '\n')

    # F-D2S-02 two-line headers for Table B3 Panel B (table11.tex) so body text stays readable.
    t11 = out / 'tables' / 'table11.tex'
    t11_lines = t11.read_text().splitlines()
    new_header = (
        r"Symbol & \makecell{weekend $\tau$ \\ median (h)} & "
        r"\makecell{weekend $\tau$ \\ p90 (h)} & "
        r"\makecell{holiday $\tau$ \\ median (h)} & "
        r"\makecell{holiday $\tau$ \\ p90 (h)} & "
        r"\makecell{weekend gap / \\ $\sigma_h\sqrt{\tau}$} & "
        r"\makecell{holiday gap / \\ $\sigma_h\sqrt{\tau}$} & "
        r"\makecell{weekend gap / \\ $g(\gamma_{\mathrm{st}}=4)$} & "
        r"\makecell{holiday gap / \\ $g(\gamma_{\mathrm{st}}=4)$} \\"
    )
    replaced = False
    for idx, line in enumerate(t11_lines):
        if line.startswith('Symbol & weekend') and 'holiday gap' in line:
            t11_lines[idx] = new_header
            replaced = True
            break
    if not replaced:
        raise SystemExit('table11 Panel B header not found for F-D2S-02 wrap')
    t11.write_text('\n'.join(t11_lines) + '\n')

    print('wrote', out, f'(keywords={len(keywords)}, main_tables={5}, alg_boxes={1})')


if __name__ == '__main__':
    main()
