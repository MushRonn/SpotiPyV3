#!/usr/bin/env python3
"""
LRC -> cinematic "lyrics typed into source code" video (1080x1920, 30fps, H.264).

  python3 lyricvideo.py song.lrc --audio song.mp3 --start 89 --end 145 -o out.mp4

Supports standard LRC ([mm:ss.xx]line) and enhanced LRC (<mm:ss.xx>word) word timing,
[offset:ms] tags and multiple timestamps per line. Lyrics are placed verbatim inside
string literals, so the text is never altered.
"""
import re, sys, os, math, bisect, argparse, subprocess, glob
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from multiprocessing import Pool

# =====================  EDIT ME  =====================================================================
# Title shown in the editor tab, the breadcrumb and the first code block.
# You can also override it per render:   python lyricvideo.py ... --title "Any title you want"
# Leave DEFAULT_TITLE = "" to use the [ti:] tag of the .lrc file instead.
DEFAULT_TITLE = "Merry Christmas, Please don't call"
# =====================================================================================================

W, H, FPS, DT = 1080, 1920, 30, 1 / 30
HERE = os.path.dirname(os.path.abspath(__file__))
def find_font():
    cands = [r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\courbd.ttf",
             "/System/Library/Fonts/Menlo.ttc", "/Library/Fonts/Menlo.ttc",
             "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"]
    cands += glob.glob(os.path.join(HERE, "*.ttf"))
    for c in cands:
        if os.path.exists(c): return c
    sys.exit("No monospace font found. Put any monospace .ttf file next to lyricvideo.py.")
FONT_B = find_font()
FS, LH, TOP, X0 = 72, 120, 240, 70
LW, LAYH = 1500, 2500
BG = (7, 9, 16)
TITLE = 'december'; TITLE_FILE = 'december'; TITLE_TEXT = 'December'
COL = dict(kw=(255, 92, 170), fn=(80, 225, 205), var=(120, 200, 255), str=(255, 184, 80),
           p=(214, 222, 238), cm=(255, 110, 160), op=(255, 92, 170), num=(190, 140, 255))

_WARNED = set()
def _warn(where, e):
    """Print each distinct problem once instead of crashing the whole render."""
    k = (where, type(e).__name__, str(e)[:60])
    if k not in _WARNED:
        _WARNED.add(k); print(f'  [warn] {where}: {type(e).__name__}: {e}', flush=True)

def fin(v, default=0.0):
    """float(v) if it is a finite number, else default (guards NaN / inf)."""
    try:
        v = float(v)
        return v if math.isfinite(v) else default
    except Exception:
        return default

def clean_track(a, default=0.0):
    """Replace NaN/inf by the previous good value so the camera never jumps or breaks."""
    a = np.asarray(a, dtype=np.float64).copy()
    last = default
    for i in range(len(a)):
        if math.isfinite(a[i]): last = a[i]
        else: a[i] = last
    return a

def ensure_ffmpeg():
    """Make ffmpeg findable even when the terminal's PATH is stale (Windows)."""
    import shutil
    if shutil.which('ffmpeg') and shutil.which('ffprobe'): return True
    if os.name == 'nt':
        try:
            import winreg
            extra = []
            for root, sub in ((winreg.HKEY_LOCAL_MACHINE, r'SYSTEM\CurrentControlSet\Control\Session Manager\Environment'),
                              (winreg.HKEY_CURRENT_USER, 'Environment')):
                try:
                    with winreg.OpenKey(root, sub) as k: extra.append(os.path.expandvars(winreg.QueryValueEx(k, 'Path')[0]))
                except OSError: pass
            os.environ['PATH'] = os.environ.get('PATH', '') + ';' + ';'.join(extra)
        except Exception: pass
        if not shutil.which('ffmpeg'):
            base = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Microsoft', 'WinGet', 'Packages')
            hits = glob.glob(os.path.join(base, '**', 'ffmpeg.exe'), recursive=True)
            if hits: os.environ['PATH'] += ';' + os.path.dirname(hits[0])
    return bool(shutil.which('ffmpeg') and shutil.which('ffprobe'))

# ----------------------------------------------------------------- LRC parsing
STAMP = re.compile(r'\[(\d+):(\d+(?:[.:]\d+)?)\]')
WSTAMP = re.compile(r'<(\d+):(\d+(?:[.:]\d+)?)>')
def _t(m, s): return int(m) * 60 + float(s.replace(':', '.'))

def parse_lrc(path):
    offset, out = 0.0, []
    for raw in open(path, encoding='utf-8-sig'):
        raw = raw.rstrip('\r\n')
        mo = re.match(r'\s*\[offset:\s*([+-]?\d+)\]', raw, re.I)
        if mo: offset = int(mo.group(1)) / 1000; continue
        stamps = STAMP.findall(raw)
        if not stamps: continue
        body = STAMP.sub('', raw)
        words = None
        if WSTAMP.search(body):
            parts = WSTAMP.split(body)          # [pre, m, s, text, m, s, text ...]
            segs = []
            for k in range(1, len(parts), 3):
                segs.append((_t(parts[k], parts[k + 1]), parts[k + 2]))
            full = ''.join(s for _, s in segs)
            lead = len(full) - len(full.lstrip())
            text = ' '.join(full.split())
            words, pos = [], 0
            for wt, s in segs:
                c0 = max(0, pos - lead); pos += len(s); c1 = max(c0, min(len(text), pos - lead))
                if c1 > c0: words.append([wt - offset, c0, c1])
        else:
            text = ' '.join(body.split())
        for m, s in stamps:
            t = _t(m, s) - offset
            out.append(dict(t=t, text=text, words=words and [list(w) for w in words]))
    out.sort(key=lambda d: d['t'])
    ded = []
    for d in out:
        if ded and abs(ded[-1]['t'] - d['t']) < 0.01 and ded[-1]['text'] == d['text']: continue
        ded.append(d)
    return ded

# --------------------------------------------------------------- document model
TPL = [  # (prefix tokens, suffix tokens) ; lyric sits inside the string literal
    ([('i', 'var'), ('.', 'p'), ('say', 'fn'), ('(', 'p'), ('"', 'str')], [('"', 'str'), (')', 'p'), (';', 'p')]),
    ([('await', 'kw'), (' ', 'p'), ('heart', 'var'), ('.', 'p'), ('sing', 'fn'), ('(', 'p'), ('"', 'str')], [('"', 'str'), (')', 'p'), (';', 'p')]),
    ([('memory', 'var'), ('.', 'p'), ('recall', 'fn'), ('(', 'p'), ('"', 'str')], [('"', 'str'), (')', 'p')]),
    ([('return', 'kw'), (' ', 'p'), ('feel', 'fn'), ('(', 'p'), ('"', 'str')], [('"', 'str'), (')', 'p'), (';', 'p')]),
    ([('@T', 'var'), ('.', 'p'), ('again', 'fn'), ('(', 'p'), ('now', 'var'), (' ', 'p'), ('=>', 'op'), (' ', 'p'), ('"', 'str')], [('"', 'str'), (')', 'p'), (';', 'p')]),
    ([('const', 'kw'), (' ', 'p'), ('line', 'var'), (' ', 'p'), ('=', 'op'), (' ', 'p'), ('"', 'str')], [('"', 'str'), (';', 'p')]),
    ([('console', 'var'), ('.', 'p'), ('log', 'fn'), ('(', 'p'), ('"', 'str')], [('"', 'str'), (')', 'p'), (';', 'p')]),
    ([('heart', 'var'), ('.', 'p'), ('beat', 'fn'), ('(', 'p'), ('()', 'p'), (' ', 'p'), ('=>', 'op'), (' ', 'p'), ('say', 'fn'), ('(', 'p'), ('"', 'str')], [('"', 'str'), (')', 'p'), (')', 'p'), (';', 'p')]),
]
HEADER = [
    [('import', 'kw'), (' ', 'p'), ('{', 'p'), (' ', 'p'), ('heart', 'var'), (',', 'p'), (' ', 'p'), ('memory', 'var'), (' ', 'p'), ('}', 'p'), (' ', 'p'), ('from', 'kw'), (' ', 'p'), ('"./again"', 'str'), (';', 'p')],
    [],
    [('async', 'kw'), (' ', 'p'), ('function', 'kw'), (' ', 'p'), ('@T', 'fn'), ('()', 'p'), (' ', 'p'), ('{', 'p')],
]
NH = len(HEADER)
def make_header():
    import textwrap
    h = [HEADER[0], [], [('const', 'kw'), (' ', 'p'), ('title', 'var'), (' ', 'p'), ('=', 'op'), (' ', 'p'), ('[', 'p')]]
    for part in textwrap.wrap(TITLE_TEXT.replace('"', "'"), 18) or [TITLE_TEXT]:
        h.append([('  ', 'p'), ('"' + part + '"', 'str'), (',', 'p')])
    h += [[('];', 'p')], [], HEADER[2]]
    return h

class Line: pass
def sub(toks): return [(x.replace('@T', TITLE), ck) for x, ck in toks]

def build_doc(lrc, start, dur, context):
    lines = [d for d in lrc]
    idx_in = [i for i, d in enumerate(lines) if d['t'] >= start]
    first = idx_in[0] if idx_in else len(lines)
    # also keep the line that is already being sung at `start`
    if first > 0 and (first >= len(lines) or lines[first]['t'] - start > 0.05): first -= 1
    first = max(0, first - context)
    sel = [d for d in lines[first:] if d['t'] - start <= dur and not (d['text'] == '' and d['t'] - start >= dur - 0.5)]
    doc = []
    for h in HEADER:
        L = Line(); L.t = None; L.prefix = sub(h); L.suffix = []; L.text = ''; L.words = None; L.ck = 'str'; L.sq = False; doc.append(L)
    for n, d in enumerate(sel):
        L = Line(); L.t = d['t'] - start; L.text = d['text']; L.sq = (n % 3 == 1)
        L.words = [[w[0] - start, w[1], w[2]] for w in d['words']] if d['words'] else None
        nxt = sel[n + 1]['t'] - start if n + 1 < len(sel) else L.t + 4.0
        L.end = nxt
        if L.text == '':
            L.prefix = [('    ', 'p'), ('// ', 'cm')]; L.suffix = []; L.text = '...'; L.ck = 'cm'; L.words = None; L.sq = False
            L.end = min(L.end, L.t + 1.0)
        else:
            pre, suf = TPL[(n * 3) % len(TPL)]
            L.prefix = [('    ', 'p')] + sub(pre); L.suffix = suf; L.ck = 'str'
        doc.append(L)
    return doc

def plen(L): return sum(len(s) for s, _ in L.prefix)

def content_chars(L, t):
    n = len(L.text)
    if L.words:
        c = 0.0
        for k, (wt, c0, c1) in enumerate(L.words):
            wend = L.words[k + 1][0] if k + 1 < len(L.words) else L.end
            if t >= wt: c = c0 + (c1 - c0) * min(1.0, (t - wt) / max(1e-3, (wend - wt) * 0.75))
        return n if (t >= L.end) else int(round(c))
    T = max(0.5, min((L.end - L.t) * 0.85, n * 0.14 + 0.6))
    return int(round(n * min(1.0, max(0.0, (t - L.t) / T))))

def line_state(L, t):
    """-> (exists, prefix_chars_shown, content_chars_shown, suffix_visible, typing)"""
    P = plen(L)
    if L.t is None: return True, P, 0, True, False
    ts = L.t - 0.30
    if t < ts: return False, 0, 0, False, False
    f = (t - ts) / 0.28
    np_ = int(math.ceil(P * min(1.0, f)))
    if np_ < P: return True, np_, 0, False, True
    c = content_chars(L, t)
    return True, P, c, True, c < len(L.text)

# ------------------------------------------------------------------- audio / camera
def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)

def audio_env(path, start, dur, N):
    if not path: 
        t = np.arange(N) / FPS
        return np.clip(0.45 + 0.35 * np.maximum(0, np.sin(2 * np.pi * t * 2)) ** 4, 0, 1)
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(start), '-t', str(dur), '-i', path, '-ac', '1', '-ar', '8000', '-f', 'f32le', '-'],
                         capture_output=True).stdout
    a = np.nan_to_num(np.frombuffer(raw, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    spf = 8000 // FPS
    n = min(N, len(a) // spf)
    r = np.sqrt((a[:n * spf].reshape(n, spf) ** 2).mean(1)) if n else np.zeros(1)
    r = np.pad(r, (0, N - len(r)))
    r = r / (np.percentile(r, 95) + 1e-6)
    out, s = np.zeros(N), 0.0
    for i in range(N):                       # fast attack / slow release
        s = r[i] if r[i] > s else s + (r[i] - s) * 0.12
        out[i] = s
    return np.clip(np.nan_to_num(out, nan=0.4, posinf=1.2, neginf=0.0), 0, 1.2)

def build_tracks(doc, N, env, D):
    starts = [L.t - 0.30 for L in doc[NH:]]
    tr = {k: np.zeros(N) for k in ('cx', 'cy', 'z', 'yaw', 'roll', 'pitch', 'fy', 'act')}
    sx = sy = sf = None; top_cy = None
    for f in range(N):
        t = f * DT
        k = bisect.bisect_right(starts, t) - 1
        a = NH + k if k >= 0 else NH - 1
        L = doc[a]
        _, np_, c, _, _ = line_state(L, t + 0.30)          # look ahead: camera leads the cursor
        cur_x = fin(X0 + (np_ + c) * CW, X0)
        ly = TOP + a * LH + LH / 2
        ty = ly + 77
        tl = L.t if (L.t is not None) else -99
        bump = 0.05 * math.exp(-max(0, t - tl) / 0.7)
        z = (1.07 + 0.07 * math.sin(2 * math.pi * t / 17 + 0.5)) * (0.84 + 0.16 * ease(t / 2.2))
        z += bump + 0.03 * (fin(env[f], 0.4) - 0.4) + 0.09 * ease((t - (D - 3.5)) / 3.5)
        z = min(1.45, max(0.75, fin(z, 1.07)))
        # leftmost camera position that still shows the start of the line (accounts for zoom + warp overscan)
        min_cx = 20 + 540.0 / (z * 1.10) * 1.12
        tx = max(min_cx, cur_x - 0.40 * 540.0 / (z * 1.10))   # cursor sits at most ~70% across
        if sx is None: sx, sy, sf = tx, ty, ly; top_cy = min(1000.0, ty)
        kk = lambda tau: 1 - math.exp(-DT / tau)
        sx += (tx - sx) * kk(0.12); sy += (ty - sy) * kk(0.35); sf += (ly - sf) * kk(0.10)
        sx = max(fin(sx, min_cx), min_cx)
        tr['cx'][f] = sx
        tr['cy'][f] = top_cy + (sy - top_cy) * ease(t / 2.0)
        tr['z'][f] = z
        tr['yaw'][f] = 0.05 * math.sin(2 * math.pi * t / 11) + 0.02
        tr['roll'][f] = 0.04 * math.sin(2 * math.pi * t / 13 + 1)
        tr['pitch'][f] = 0.03 * math.sin(2 * math.pi * t / 9 + 2)
        tidx = 3 + (NH - 7) / 2.0
        title_y = TOP + tidx * LH + LH / 2
        tr['fy'][f] = title_y + (sf - title_y) * ease((t - 0.2) / 1.0); tr['act'][f] = a
    dflt = dict(cx=LW / 2, cy=1000.0, z=1.07, yaw=0.0, roll=0.0, pitch=0.0, fy=H / 2, act=NH)
    for k in tr: tr[k] = clean_track(tr[k], dflt[k])
    tr['act'] = np.clip(tr['act'], 0, len(doc) - 1)
    return tr

# ------------------------------------------------------------------- rendering
FONT = FONT_B and ImageFont.truetype(FONT_B, FS)
FSM = ImageFont.truetype(FONT_B, 34)
CW = FONT.getlength("M")
BGA = np.array(BG, np.float32)

def mixc(c, b):
    b = min(1.0, max(0.0, fin(b, 1.0)))
    return tuple(int(c[i] * b + BG[i] * (1 - b)) for i in range(3))

def put_text(d, x, base, s, fill):
    """Draw s at (x, base) - only the characters that are actually inside the layer, and never raises.
    (The font is monospaced, so skipping off-screen characters does not move the visible ones.)"""
    try:
        x, base = fin(x, None), fin(base, None)
        if x is None or base is None or not s: return
        if base < -2 * LH or base > LAYH + 2 * LH: return
        k0 = max(0, int(math.floor(-x / CW)) - 1)
        k1 = min(len(s), int(math.ceil((LW - x) / CW)) + 2)
        if k1 <= k0: return
        d.text((x + k0 * CW, base), s[k0:k1], font=FONT, fill=fill, anchor='ls')
    except Exception as e:
        _warn('text', e)

def draw_tokens(d, toks, x, base, nchars, b):
    n = 0
    nchars = int(fin(nchars, 0))
    for s, ck in toks:
        if n >= nchars: break
        s = s[:nchars - n]
        put_text(d, x + n * CW, base, s, mixc(COL[ck], b))
        n += len(s)

def draw_chrome(d, ox, oy):
    d.rectangle([-6000, -oy - 400, 9000, 95 - oy], fill=(14, 17, 29))
    tw = int(112 + FSM.getlength(TITLE_FILE + '.ts') + 90)
    d.rectangle([0 - ox, 0 - oy, tw - ox, 95 - oy], fill=(8, 10, 18))
    d.rectangle([0 - ox, 0 - oy, tw - ox, 5 - oy], fill=(60, 150, 255))
    d.rounded_rectangle([30 - ox, 26 - oy, 90 - ox, 72 - oy], 6, fill=(49, 120, 198))
    d.text((60 - ox, 50 - oy), 'TS', font=FSM, fill=(255, 255, 255), anchor='mm')
    d.text((112 - ox, 50 - oy), TITLE_FILE + '.ts', font=FSM, fill=(214, 222, 235), anchor='lm')
    d.text((tw - 45 - ox, 50 - oy), '×', font=FSM, fill=(130, 140, 160), anchor='mm')
    d.rectangle([-6000, 95 - oy, 9000, 170 - oy], fill=(9, 11, 19))
    d.text((30 - ox, 133 - oy), f'src  ›  {TITLE_FILE}.ts  ›  {TITLE}()', font=FSM, fill=(110, 122, 148), anchor='lm')

def draw_layer(doc, t, camx, camy, act):
    camx, camy = fin(camx, LW / 2), fin(camy, 1000.0)
    act = int(min(max(fin(act, NH), 0), len(doc) - 1))
    ox, oy = camx - LW / 2, camy - LAYH / 2
    img = Image.new('RGB', (LW, LAYH), BG)
    d = ImageDraw.Draw(img)
    if oy < 260:
        try: draw_chrome(d, ox, oy)
        except Exception as e: _warn('chrome', e)
    cursor = None
    for i, L in enumerate(doc):
        y = TOP + i * LH
        if y + LH < oy or y > oy + LAYH: continue
        ex, np_, c, suf, typing = line_state(L, t)
        if not ex or i > act: continue
        dist = act - i
        b = 1.0 if dist == 0 else max(0.30, 0.66 - 0.12 * (dist - 1))
        if i < NH: b = max(b, 1.0 - 0.7 * ease((t - 0.4) / 1.4))   # title block bright at the start
        ly = y - oy; base = ly + LH * 0.72; x = X0 - ox
        if dist == 0:
            d.rectangle([-6000, ly, 9000, ly + LH], fill=(17, 20, 33))
        P = plen(L)
        draw_tokens(d, L.prefix, x, base, np_, b)
        if np_ >= P:
            if c:
                put_text(d, x + P * CW, base, L.text[:c], mixc(COL[L.ck], b))
            if suf and L.suffix:
                draw_tokens(d, L.suffix, x + (P + c) * CW, base, 999, b)
            if L.sq and c >= len(L.text) and L.text:
                xs, xe = x + P * CW, x + (P + c) * CW; yy = base + 16
                pts = [(xs + k * 9, yy + (5 if (k % 2) else 0)) for k in range(int((xe - xs) / 9) + 1)]
                if len(pts) > 1: d.line(pts, fill=mixc((255, 70, 100), b), width=3)
        if dist == 0: cursor = (x + (np_ + c) * CW, base, typing or np_ < P)
    if cursor:
        cxp, base, typing = cursor
        if math.isfinite(cxp) and (typing or (t * 1000) % 1060 < 560):
            d.rectangle([cxp + 2, base - FS * 0.86, cxp + 11, base + FS * 0.22], fill=(205, 232, 255))
    return np.asarray(img)

# static look layers
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
_xn, _yn = _xx / W, _yy / H
VIG = (1.0 - 0.75 * np.clip(((_xn - 0.5) ** 2 * 1.3 + (_yn - 0.5) ** 2 * 0.9) * 2.2, 0, 1) ** 1.3).astype(np.float32)
NEON = (np.exp(-((_xn - 0.0) ** 2 + (_yn - 0.12) ** 2) / 0.12)[..., None] * np.array([255, 40, 150], np.float32)
        + np.exp(-((_xn - 1.0) ** 2 + (_yn - 0.88) ** 2) / 0.14)[..., None] * np.array([30, 190, 255], np.float32)).astype(np.float32) * 0.16
del _yy, _xx, _xn, _yn
def sstep(e0, e1, x): x = np.clip((x - e0) / (e1 - e0), 0, 1); return x * x * (3 - 2 * x)

def render_frame(f, doc, tr, env, D):
    t = f * DT
    z = min(1.45, max(0.75, fin(tr['z'][f], 1.07)))
    yaw, roll, pitch = fin(tr['yaw'][f]), fin(tr['roll'][f]), fin(tr['pitch'][f])
    cam_x, cam_y = fin(tr['cx'][f], LW / 2), fin(tr['cy'][f], 1000.0)
    env = np.nan_to_num(np.asarray(env, dtype=np.float64), nan=0.4, posinf=1.2, neginf=0.0)   # no NaN into the glow maths
    layer = draw_layer(doc, t, cam_x, cam_y, int(fin(tr['act'][f], NH)))
    sh = (3 * math.sin(t * 7.3) + 2 * math.sin(t * 13.1), 3 * math.sin(t * 5.9 + 1) + 2 * math.sin(t * 11.3))
    src = np.float32([[LW / 2 + s * 540 / z, LAYH / 2 + u * 960 / z] for s, u in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    ty_ = yaw * H; px = pitch * W
    dst = np.float32([[px, ty_], [W - px, -ty_], [W + px, H + ty_], [-px, H - ty_]])
    c, s_ = math.cos(roll), math.sin(roll); ctr = np.float32([W / 2, H / 2])
    dst = ctr + ((dst - ctr) @ np.float32([[c, s_], [-s_, c]])) * 1.10 + np.float32(sh)
    img = cv2.warpPerspective(layer, cv2.getPerspectiveTransform(src, dst), (W, H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=BG)
    fy = fin(H / 2 + (fin(tr['fy'][f], H / 2) - cam_y) * z * 1.10, H / 2)
    # depth of field
    half = cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    b1 = cv2.GaussianBlur(half, (0, 0), 3.5).astype(np.float32); b2 = cv2.GaussianBlur(half, (0, 0), 10).astype(np.float32)
    yh = (np.arange(H // 2, dtype=np.float32) * 2 - fy)
    dist = np.abs(yh)
    m2 = sstep(420, 1000, dist)[:, None, None]
    hb = b1 * (1 - m2) + b2 * m2
    hb = cv2.resize(hb, (W, H), interpolation=cv2.INTER_LINEAR)
    M = sstep(110, 330, np.abs(np.arange(H, dtype=np.float32) - fy))[:, None, None]
    out = img.astype(np.float32) * (1 - M) + hb * M
    # bloom + anamorphic streak
    q = cv2.resize(out, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    g1 = cv2.GaussianBlur(q, (0, 0), 3); g2 = cv2.GaussianBlur(q, (0, 0), 12)
    sl = max(0, int(fy / 4 - 45)); sr = min(H // 4, int(fy / 4 + 45))
    strk = np.zeros_like(q)
    if sr > sl: strk[sl:sr] = cv2.GaussianBlur(q[sl:sr], (0, 0), sigmaX=70, sigmaY=3)
    e = float(env[f])
    glow = g1 * 0.55 + g2 * 1.0 + strk * 0.7
    out += cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR) * (0.75 + 0.5 * e)
    # reflection below the active line
    y1 = int(fy + LH * z * 0.55); hr = int(LH * z * 1.1)
    if 0 < y1 - hr and y1 + hr < H:
        band = cv2.GaussianBlur(out[y1 - hr:y1][::-1], (0, 0), 6)
        out[y1:y1 + hr] += band * np.linspace(0.32, 0, hr, dtype=np.float32)[:, None, None]
    out += NEON * (0.55 + 0.9 * e)
    out *= VIG[..., None]
    out += np.random.default_rng(f).standard_normal((H, W, 1), dtype=np.float32) * 2.2
    fade = min(1.0, t / 0.5) * min(1.0, (D - t) / 0.8)
    out *= fade
    out = np.nan_to_num(out, nan=0.0, posinf=255.0, neginf=0.0)
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

# ------------------------------------------------------------------- driver
G = {}
def work(job):
    import traceback
    cv2.setNumThreads(1)
    path, f0, f1 = job
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-preset', 'medium', '-crf', '15', '-pix_fmt', 'yuv420p', '-g', '30', '-threads', '1', path + '.tmp.mp4'],
                         stdin=subprocess.PIPE)
    last, bad = None, 0
    for f in range(f0, f1):
        try:
            last = render_frame(f, G['doc'], G['tr'], G['env'], G['D']).tobytes()
        except Exception:
            bad += 1                         # never abort the whole video because of one frame
            if bad <= 2:
                print(f'  [warn] frame {f} ({f / FPS:.2f}s) failed - repeating the previous frame. Reason:', flush=True)
                traceback.print_exc()
            if last is None: last = np.full((H, W, 3), BG[::-1], np.uint8).tobytes()
        try:
            p.stdin.write(last)
        except (BrokenPipeError, OSError):
            raise RuntimeError('ffmpeg stopped unexpectedly while encoding (see the ffmpeg message above).')
    p.stdin.close(); rc = p.wait()
    if rc != 0: raise RuntimeError(f'ffmpeg exited with code {rc} while writing {path}')
    os.replace(path + '.tmp.mp4', path)
    if bad: print(f'  [warn] {bad} frame(s) in this piece used the fallback.', flush=True)
    return path

def parse_time(s):
    s = str(s)
    if ':' in s: m, r = s.split(':'); return int(m) * 60 + float(r)
    return float(s)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('lrc', nargs='?', default='lyrics.lrc'); ap.add_argument('--audio', default='song.mp3'); ap.add_argument('--start', default='1:29'); ap.add_argument('--end', default='2:25')
    ap.add_argument('-o', '--out', default=None); ap.add_argument('--work', default=None)
    ap.add_argument('--title', default=None, help='title shown in the editor tab / code (default: DEFAULT_TITLE at the top of this file, else [ti:] tag in the LRC, else audio file name)')
    ap.add_argument('--context', type=int, default=3, help='earlier lyric lines shown above the start (dimmed)')
    ap.add_argument('--from', dest='frm', type=float, default=0.0, help='render only from this second of the output (preview)')
    ap.add_argument('--len', type=float, default=None, help='render only this many seconds (preview)')
    ap.add_argument('--chunk', type=int, default=90)
    ap.add_argument('--size', type=int, default=None, help='code text size in px (default 72; smaller shows more of each line)')
    ap.add_argument('--full', action='store_true', help='render the whole song (start 0, end = audio length)')
    a = ap.parse_args()
    import shutil
    if not ensure_ffmpeg(): sys.exit("ffmpeg not found. Install it (winget install ffmpeg), then reopen the terminal.")
    if not os.path.exists(a.lrc): sys.exit(f"Can't find {a.lrc} - put it in the same folder as lyricvideo.py (or run from that folder).")
    if a.audio and not os.path.exists(a.audio):
        print(f"WARNING: {a.audio} not found - rendering without audio."); a.audio = None
    if a.full:
        if not a.audio: sys.exit("--full needs the audio file to know the song length.")
        r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', a.audio], capture_output=True, text=True)
        a.start, a.end = '0', r.stdout.strip()
    import hashlib
    title = a.title or DEFAULT_TITLE
    if not title:
        mt = re.search(r'^\s*\[ti:\s*(.+?)\s*\]', open(a.lrc, encoding='utf-8-sig').read(), re.M | re.I)
        title = mt.group(1) if mt else (os.path.splitext(os.path.basename(a.audio))[0] if a.audio else 'song')
    raw_title = title
    words = re.findall(r'[a-z0-9]+', re.sub(r"['\u2019]", '', title.lower())) or ['song']
    fname = '_'.join(words)[:40].strip('_')
    ident = words[0][:14]
    for w in words[1:]:
        if len(ident) + len(w) > 14: break
        ident += w.capitalize()
    if ident[0].isdigit(): ident = '_' + ident
    TITLE, TITLE_FILE, title = ident, fname, fname
    TITLE_TEXT = raw_title
    HEADER[:] = make_header(); NH = len(HEADER)
    if not a.out: a.out = f"{title}_{'full' if a.full else 'code'}.mp4"
    start = parse_time(a.start)
    if a.end: end = parse_time(a.end)
    else: end = start + 56
    D = end - start; N = int(round(D * FPS))
    if a.size:
        FS = a.size; LH = int(FS * 1.67); FONT = ImageFont.truetype(FONT_B, FS); CW = FONT.getlength("M")
    key = hashlib.md5(open(a.lrc, 'rb').read() + open(__file__, 'rb').read() + f'{title}{start}{end}{FS}'.encode()).hexdigest()
    if not a.work: a.work = os.path.join(HERE, 'render_video')
    print('title:', title, '| output:', a.out)
    kf = os.path.join(a.work, 'key.txt')
    if os.path.isdir(a.work) and (not os.path.exists(kf) or open(kf).read() != key):
        shutil.rmtree(a.work, ignore_errors=True)       # settings changed -> old pieces are stale
    os.makedirs(a.work, exist_ok=True)
    open(kf, 'w').write(key)
    lrc = parse_lrc(a.lrc)
    doc = build_doc(lrc, start, D, a.context)
    env = audio_env(a.audio, start, D, N)
    tr = build_tracks(doc, N, env, D)
    G.update(doc=doc, tr=tr, env=env, D=D)
    f_a = int(a.frm * FPS); f_b = N if a.len is None else min(N, f_a + int(a.len * FPS))
    jobs = []
    for i, f0 in enumerate(range(f_a, f_b, a.chunk)):
        p = f'{a.work}/seg_{f0:05d}.mp4'
        if not os.path.exists(p): jobs.append((p, f0, min(f_b, f0 + a.chunk)))
    print(f'{len(doc) - NH} doc lines, {N} frames, {len(jobs)} chunks to render', flush=True)
    for j in jobs:
        work(j); print('done', j[0], flush=True)
    segs = sorted(glob.glob(f'{a.work}/seg_*.mp4'))
    segs = [s for s in segs if f_a <= int(re.search(r'seg_(\d+)', s).group(1)) < f_b]
    lst = f'{a.work}/list.txt'; open(lst, 'w').write(''.join("file '%s'\n" % s.replace('\\', '/') for s in segs))
    vid = f'{a.work}/video_only.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', vid], check=True)
    dur_out = (f_b - f_a) / FPS
    if a.audio:
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', vid, '-ss', str(start + f_a / FPS), '-t', str(dur_out), '-i', a.audio,
                        '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
                        '-af', f'afade=t=in:d=0.3,afade=t=out:st={max(0, dur_out - 0.8)}:d=0.8', '-t', str(dur_out), '-movflags', '+faststart', a.out], check=True)
    else:
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', vid, '-c', 'copy', '-movflags', '+faststart', a.out], check=True)
    shutil.rmtree(a.work, ignore_errors=True)
    print('wrote', a.out, '(temporary pieces deleted)')