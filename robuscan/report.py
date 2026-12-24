"""The scan result as a small HTML page: a verdict, where the model stands, and which detail it reacts to."""
import math
from html import escape

STYLE = """<style>
.rs{--ink:#191919;--soft:#666;--line:#e2e2de;--bar:#257de0;--good:#008a17;--warn:#a86a00;--bad:#c9302c;color:var(--ink);font-family:system-ui,-apple-system,"Segoe UI",sans-serif;max-width:680px}
.dark .rs{--ink:#efefef;--soft:#a5a5a5;--line:#3a3a3a;--bar:#338ced;--good:#3fc95a;--warn:#e0a030;--bad:#f07a72}
.rs .top{display:flex;gap:20px;align-items:center;margin:4px 0 26px}
.rs .grade{flex:none;width:76px;height:76px;border-radius:16px;border:3px solid currentColor;display:grid;place-items:center;font-size:42px;font-weight:700}
.rs .good{color:var(--good)} .rs .warn{color:var(--warn)} .rs .bad{color:var(--bad)}
.rs h2{margin:0 0 4px;font-size:24px;color:var(--ink)} .rs p{margin:0;color:var(--soft);font-size:15px;line-height:1.45}
.rs h3{margin:26px 0 2px;font-size:16px;color:var(--ink)} .rs svg{width:100%;height:auto;display:block}
button.primary{background:#257de0!important;border-color:#257de0!important}
.rs text{font:13px system-ui,sans-serif;fill:var(--soft)} .rs text.me{fill:var(--ink);font-weight:700}
</style>"""
W, LOW, HIGH = 680, 0.02, 0.5
KNOWN = ((0.0342, "adversarially trained"), (0.2273, "no defence"))      # the first is two models, 0.032 and 0.036


def at(x): return 20 + (W - 40) * math.log(min(max(x, LOW), HIGH) / LOW) / math.log(HIGH / LOW)


def scale(value, name):
    x = at(value); side = "start" if x < 90 else "end" if x > W - 90 else "middle"
    marks = "".join(f'<circle cx="{at(v):.0f}" cy="46" r="5" fill="var(--soft)"/><text x="{at(v):.0f}" y="74" text-anchor="middle">{label}</text>' for v, label in KNOWN)
    return (f'<svg viewBox="0 0 {W} 104" role="img" aria-label="MeanLip {value:.3f}, on a scale from calm to jumpy"><line x1="20" x2="{W - 20}" y1="46" y2="46" stroke="var(--line)" stroke-width="4" stroke-linecap="round"/>{marks}'
            f'<circle cx="{x:.0f}" cy="46" r="9" fill="var(--bar)"/><text class="me" x="{x:.0f}" y="24" text-anchor="{side}">{escape(name)}: {value:.3f}</text>'
            f'<text x="20" y="100">calm</text><text x="{W - 20}" y="100" text-anchor="end">jumpy</text></svg>')


def bands(values):
    top, n = max(values) or 1, len(values); step = (W - 40) / n; out = ""
    for i, v in enumerate(values):
        h = max(2, 130 * v / top); x = 20 + i * step
        out += f'<rect x="{x:.1f}" y="{146 - h:.1f}" width="{step - 6:.1f}" height="{h:.1f}" rx="4" fill="var(--bar)"><title>band {i}: {v:.4f}</title></rect>'
    return f'<svg viewBox="0 0 {W} 172" role="img" aria-label="Reaction for each of {n} frequency bands">{out}<line x1="20" x2="{W - 20}" y1="147" y2="147" stroke="var(--line)"/><text x="20" y="168">smooth shapes</text><text x="{W - 20}" y="168" text-anchor="end">fine texture</text></svg>'


def page(result, name):
    grade = result["grade"]; tone = {"A": "good", "B": "warn", "C": "warn"}.get(grade, "bad"); values = [float(v) for v in result["band_lipschitz"][:-1]]      # the last band is always empty
    third = values.index(max(values)) * 3 // len(values); where = ("smooth shapes", "medium detail", "fine texture")[third]
    return (f'{STYLE}<div class="rs"><div class="top"><div class="grade {tone}">{grade}</div><div><h2>{result["zone"]}</h2><p>{result["recommendation"]}</p></div></div>'
            f'<h3>How much it reacts to tiny changes</h3>{scale(result["mean_lip"], name)}<h3>What it reacts to</h3><p>Mostly {where}.</p>{bands(values)}</div>')


EMPTY = f'{STYLE}<div class="rs"><p>The report shows up here. A scan takes about half a minute.</p></div>'
