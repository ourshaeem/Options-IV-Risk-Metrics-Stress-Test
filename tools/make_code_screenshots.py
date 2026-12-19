#!/usr/bin/env python3
"""Render syntax-highlighted PNG "screenshots" of the key code regions for the report.

    python tools/make_code_screenshots.py           # VS Code Light+ -> report_assets/code_screenshots/
    python tools/make_code_screenshots.py --dark    # VS Code Dark+  -> report_assets/code_screenshots/dark/

Every snippet is located by *function name* (Python's ast module), so the images
stay correct when code moves, and the line numbers shown are the real ones in
the file.  Lines that contain a `highlight` pattern get a coloured band.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pygments.lexers import PythonLexer
from pygments.token import Comment, Keyword, Name, Number, Operator, String, Token

ROOT = Path(__file__).resolve().parents[1]
_MPL_FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"   # bundled fallbacks
MONO_FONTS = ("/System/Library/Fonts/Menlo.ttc",                   # VS Code default on macOS
              "C:/Windows/Fonts/consola.ttf",                      # Consolas on Windows
              str(_MPL_FONTS / "DejaVuSansMono.ttf"))              # anywhere else
UI_FONTS = ("/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc",
            "C:/Windows/Fonts/segoeui.ttf", str(_MPL_FONTS / "DejaVuSans.ttf"))


def first_font(candidates, size):
    path = next(p for p in candidates if Path(p).exists())
    return ImageFont.truetype(path, size)


@dataclass(frozen=True)
class Snippet:
    name: str                  # output file stem
    path: str                  # source file, relative to the project root
    functions: tuple           # top-level functions to show, in file order
    highlight: tuple = ()      # a line containing any of these substrings is highlighted


SNIPPETS = (
    Snippet("01_black_scholes_pricing_and_vega", "quantstress/black_scholes.py",
            ("d1_d2", "bs_call", "bs_vega"),
            ("vol_sqrt_t = sigma * np.sqrt(T)", "np.exp(-0.5 * d1 * d1)")),
    Snippet("02_newton_raphson_unguarded", "quantstress/iv_solvers.py", ("newton_iv",),
            ("with np.errstate(all=fp_errors)", "sigma = sigma - err / vega")),
    Snippet("03_hybrid_newton_bisection", "quantstress/iv_solvers.py", ("hybrid_iv",),
            ("if not c_min < C_mkt < c_max", "if vega > vega_min else np.nan", "if lo < cand < hi:",
             "sigma = 0.5 * (lo + hi)")),
    Snippet("04_bisection_and_brent", "quantstress/iv_solvers.py", ("bisection_iv", "brent_iv"),
            ("mid = 0.5 * (lo + hi)", "if err > 0:", "root, info = brentq(")),
    Snippet("05_ieee754_trap_and_underflow", "quantstress/experiments/iv_experiment.py",
            ("trapped_newton", "underflow_rows"),
            ('fp_errors="raise"', "except FloatingPointError", "float_class(value)")),
    Snippet("06_naive_one_pass_variance", "quantstress/variance.py", ("naive_variance",),
            ("return (s2 - s1 * s1 / n) / (n - 1)",)),
    Snippet("07_welford_online_variance", "quantstress/variance.py", ("welford_variance",),
            ("delta = xk - mean", "mean += delta / T(k)", "m2 += delta * (xk - mean)")),
    Snippet("08_kahan_sum_and_two_pass", "quantstress/variance.py",
            ("kahan_sum", "two_pass_kahan_variance"),
            ("c = (t - total) - y", "d = x - mean")),
    Snippet("09_exact_reference_variance", "quantstress/variance.py", ("exact_variance",),
            (".as_integer_ratio()", "Fraction(n * s2 - s1 * s1")),
    Snippet("10_measuring_error_correctly", "quantstress/experiments/variance_experiment.py",
            ("rel_err", "condition_number", "granularity"),
            ("abs(float(value) - exact) / exact", "np.spacing(np.sum(x * x))")),
    Snippet("11_etf_covariance_and_condition_number", "quantstress/portfolio.py",
            ("etf_covariance", "condition_number"),
            ("q = c * np.sqrt(rho)", "lam = np.linalg.eigvalsh(cov)", "return lam[-1] / lam[0]")),
    Snippet("12_min_variance_weights_and_shrinkage", "quantstress/portfolio.py",
            ("min_variance_weights", "shrink_covariance"),
            ("np.linalg.solve(cov", "(1.0 - alpha) * cov + alpha * mu * np.eye(p)")),
    Snippet("13_perturbation_test", "quantstress/portfolio.py", ("perturbation_test",),
            ("noisy = cov * (1.0 + eps * (E + E.T) / 2.0)", "not_pd +=", "swings[t] =")),
    Snippet("14_regression_tests", "tests/test_implied_vol.py",
            ("test_newton_diverges_silently_on_deep_otm_call",
             "test_trapping_ieee_exceptions_exposes_the_underflow",
             "test_hybrid_never_fails_across_an_option_chain"),
            ('assert res.status == "diverged"', "pytest.raises(FloatingPointError",
             "assert res.converged, (m, days, sigma_true)")),
)

CONTROL = {"if", "elif", "else", "for", "while", "return", "try", "except", "finally", "with",
           "raise", "break", "continue", "yield", "import", "from", "as", "pass", "assert"}

THEMES = {   # colours of VS Code's default Light+ and Dark+ themes
    "light": dict(page="#ffffff", bg="#ffffff", bar="#f3f3f3", border="#d4d4d4", text="#000000",
                  gutter="#237893", title="#616161", keyword="#0000ff", control="#af00db",
                  string="#a31515", comment="#008000", number="#098658", function="#795e26",
                  cls="#267f99", variable="#001080", band="#fff4bf", accent="#e2b400",
                  shadow=(0, 0, 0, 70)),
    "dark": dict(page="#ffffff", bg="#1e1e1e", bar="#2d2d2d", border="#3c3c3c", text="#d4d4d4",
                 gutter="#858585", title="#9d9d9d", keyword="#569cd6", control="#c586c0",
                 string="#ce9178", comment="#6a9955", number="#b5cea8", function="#dcdcaa",
                 cls="#4ec9b0", variable="#9cdcfe", band="#3a3d2a", accent="#d7ba7d",
                 shadow=(0, 0, 0, 110)),
}


# ----------------------------------------------------------------------------- source handling
def function_ranges(source: str, names) -> list[tuple[int, int]]:
    """1-based inclusive line ranges of the named top-level functions, adjacent ones merged."""
    nodes = {n.name: n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
    missing = [n for n in names if n not in nodes]
    if missing:
        raise KeyError(f"functions not found: {missing}")
    spans = sorted((min([nodes[n].lineno] + [d.lineno for d in nodes[n].decorator_list]),
                    nodes[n].end_lineno) for n in names)
    lines = source.splitlines()
    merged = [list(spans[0])]
    for start, end in spans[1:]:
        between = lines[merged[-1][1]:start - 1]           # lines strictly between the two spans
        if all(not ln.strip() for ln in between):
            merged[-1][1] = end                            # only blank lines: one continuous block
        else:
            merged.append([start, end])
    return [tuple(m) for m in merged]


def colour_for(tok, value, next_value, theme) -> str:
    if tok in Comment:
        return theme["comment"]
    if tok in String:
        return theme["string"]
    if tok in Number:
        return theme["number"]
    if tok in Keyword or tok in Operator.Word:
        if tok in Keyword.Constant:
            return theme["keyword"]
        return theme["control"] if value in CONTROL else theme["keyword"]
    if tok in Name.Class or tok in Name.Exception:
        return theme["cls"]
    if tok in Name.Function or tok in Name.Decorator:
        return theme["function"]
    if tok in Name.Builtin.Pseudo:
        return theme["keyword"]
    if tok in Name:
        if next_value.startswith("("):
            return theme["function"]                       # a call: f(...)
        return theme["variable"]
    return theme["text"]


def tokenize_lines(code: str, theme) -> list[list[tuple[str, str]]]:
    """Split the lexer's token stream into per-line lists of (text, colour)."""
    toks = [(t, v) for t, v in PythonLexer(stripnl=False, ensurenl=False).get_tokens(code)]
    out, line = [], []
    for i, (tok, value) in enumerate(toks):
        nxt = next((v for _, v in toks[i + 1:] if v.strip()), "")
        colour = colour_for(tok, value, nxt, theme)
        parts = value.split("\n")
        for j, part in enumerate(parts):
            if part:
                line.append((part.replace("\t", "    "), colour))
            if j < len(parts) - 1:
                out.append(line)
                line = []
    if line:
        out.append(line)
    return out


# ----------------------------------------------------------------------------- rendering
def render(snippet: Snippet, theme_name: str, out_dir: Path, scale: int = 2) -> Path:
    theme = THEMES[theme_name]
    source = (ROOT / snippet.path).read_text()
    all_lines = source.splitlines()
    ranges = function_ranges(source, snippet.functions)

    font_px = 13 * scale
    mono = first_font(MONO_FONTS, font_px)
    ui = first_font(UI_FONTS, 12 * scale)
    char_w = mono.getlength("M")
    line_h = int(font_px * 1.55)
    pad_x, pad_y, bar_h, radius, margin = 18 * scale, 14 * scale, 30 * scale, 9 * scale, 22 * scale

    rows = []                       # (line number or None for a gap, tokens, highlighted?)
    found = set()
    for k, (start, end) in enumerate(ranges):
        if k:                       # separator between two non-adjacent functions
            prev_end = ranges[k - 1][1]
            rows.append((None, [(f"# ... lines {prev_end + 1}–{start - 1} not shown ...",
                                 theme["gutter"])], False))
        code = "\n".join(all_lines[start - 1:end])
        for offset, toks in enumerate(tokenize_lines(code, theme)):
            text = all_lines[start - 1 + offset]
            if not text.strip() and rows and rows[-1][0] is not None and not rows[-1][1]:
                continue            # collapse runs of blank lines (PEP 8's double blank lines)
            hits = {p for p in snippet.highlight if p in text}
            found |= hits
            rows.append((start + offset, toks, bool(hits)))
    unused = set(snippet.highlight) - found
    if unused:
        raise ValueError(f"{snippet.name}: highlight patterns not found: {sorted(unused)}")

    last_no = max(r[0] for r in rows if r[0] is not None)
    gutter_w = int(char_w * (len(str(last_no)) + 1.5))
    longest = max(sum(len(t) for t, _ in toks) for _, toks, _ in rows)
    win_w = int(pad_x * 2 + gutter_w + char_w * max(longest, 60) + 8 * scale)
    win_h = bar_h + pad_y * 2 + line_h * len(rows)
    W, H = win_w + 2 * margin, win_h + 2 * margin

    # soft drop shadow
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        (margin, margin + 6 * scale, margin + win_w, margin + win_h + 6 * scale),
        radius, fill=theme["shadow"])
    shadow = shadow.filter(ImageFilter.GaussianBlur(9 * scale))
    img = Image.new("RGBA", (W, H), theme["page"])
    img.alpha_composite(shadow)
    d = ImageDraw.Draw(img)

    # window, title bar, traffic lights, title
    x0, y0 = margin, margin
    d.rounded_rectangle((x0, y0, x0 + win_w, y0 + win_h), radius, fill=theme["bg"],
                        outline=theme["border"], width=max(1, scale // 2))
    d.rounded_rectangle((x0, y0, x0 + win_w, y0 + bar_h), radius, fill=theme["bar"])
    d.rectangle((x0, y0 + bar_h - radius, x0 + win_w, y0 + bar_h), fill=theme["bar"])
    d.line((x0, y0 + bar_h, x0 + win_w, y0 + bar_h), fill=theme["border"], width=max(1, scale // 2))
    for i, c in enumerate(("#ff5f57", "#febc2e", "#28c840")):
        cx, cy, r = x0 + (16 + 18 * i) * scale, y0 + bar_h // 2, 5 * scale
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=c)
    span = ", ".join(f"{a}–{b}" for a, b in ranges)
    title = f"{snippet.path}   ·   lines {span}"
    tw = d.textlength(title, font=ui)
    d.text((x0 + (win_w - tw) / 2, y0 + bar_h / 2), title, font=ui, fill=theme["title"], anchor="lm")

    # code rows
    top = y0 + bar_h + pad_y
    code_x = x0 + pad_x + gutter_w
    for i, (number, toks, hot) in enumerate(rows):
        y = top + i * line_h
        if hot:
            d.rectangle((x0 + 1, y, x0 + win_w - 1, y + line_h), fill=theme["band"])
            d.rectangle((x0 + 1, y, x0 + 1 + 3 * scale, y + line_h), fill=theme["accent"])
        label = "" if number is None else str(number)
        lw = d.textlength(label, font=mono)
        d.text((x0 + pad_x + gutter_w - lw - char_w, y + line_h / 2), label, font=mono,
               fill=theme["gutter"], anchor="lm")
        if number is None:          # dashed rule behind the "not shown" separator text
            for xs in range(int(x0 + pad_x), int(x0 + win_w - pad_x), 10 * scale):
                d.line((xs, y + line_h / 2, xs + 5 * scale, y + line_h / 2), fill=theme["border"],
                       width=max(1, scale // 2))
            text_w = char_w * sum(len(t) for t, _ in toks)
            d.rectangle((code_x - char_w, y + 2, code_x + text_w + char_w, y + line_h - 2),
                        fill=theme["bg"])
        x = code_x
        for text, colour in toks:
            d.text((x, y + line_h / 2), text, font=mono, fill=colour, anchor="lm")
            x += char_w * len(text)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{snippet.name}.png"
    img.convert("RGB").save(path, dpi=(300, 300))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dark", action="store_true", help="VS Code Dark+ colours")
    args = parser.parse_args()
    theme = "dark" if args.dark else "light"
    out_dir = ROOT / "report_assets" / "code_screenshots" / ("dark" if args.dark else "")
    for snippet in SNIPPETS:
        print(render(snippet, theme, out_dir).relative_to(ROOT))


if __name__ == "__main__":
    main()
