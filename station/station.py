#!/usr/bin/env python3
"""Pinky Echo station: a local helper for the Pinky Echo game.

It listens on 127.0.0.1:8802 only, and only answers the game page on localhost:8801 or nano1311.github.io.
For a YouTube video it:
  1. downloads the audio (yt-dlp),
  2. reads the video's own English subtitles if it has them,
  3. splits the audio into a voices stem and a music+SFX stem (BS-RoFormer),
  4. times every word with Whisper (large-v3-turbo, MLX) on the voices stem,
     and writes the subtitles itself when the video has none,
  5. guesses who speaks each line (voice fingerprints, optional).
Everything stays in ~/.pinky-echo/cache. Personal, non-commercial use.
"""
import difflib, json, os, re, shutil, subprocess, sys, threading, time, traceback, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOME = Path.home() / '.pinky-echo'
CACHE, MODELS = HOME / 'cache', HOME / 'models'
VENV_BIN = Path(sys.executable).parent
PORT = 8802
ORIGINS = {'http://localhost:8801', 'http://127.0.0.1:8801', 'https://nano1311.github.io'}
VOCAL_MODEL = 'model_bs_roformer_ep_317_sdr_12.9755.ckpt'
WHISPER = 'mlx-community/whisper-large-v3-turbo'
VERSION = 3  # bump when the line or speaker logic changes: cached results are rebuilt from the cached audio
JOBS, WORK = {}, threading.Lock()


def ffmpeg():
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    d = HOME / 'bin'
    d.mkdir(parents=True, exist_ok=True)
    link = d / 'ffmpeg'
    if not link.exists():
        link.symlink_to(exe)
    os.environ['PATH'] = f"{d}:{VENV_BIN}:{os.environ.get('PATH', '')}"
    return str(link)


PROG = {'bar': None, 'pct': None}  # progress of the step that is running now, 0..1


def watch_bars():
    """audio-separator and Whisper draw tqdm bars: remember the newest one so the job can read how far it is."""
    import tqdm
    if getattr(tqdm.tqdm, '_pinky', False):
        return
    init = tqdm.tqdm.__init__

    def __init__(self, *a, **k):
        init(self, *a, **k)
        if self.total:
            PROG['bar'] = self
    tqdm.tqdm.__init__ = __init__
    tqdm.tqdm._pinky = True


def step_pct():
    b = PROG['bar']
    if b is not None and b.total:
        return min(1.0, b.n / b.total)
    return PROG['pct']


def run_progress(cmd):
    """Run yt-dlp, reading its percentage as it downloads."""
    p = subprocess.Popen(cmd + ['--newline', '--progress'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    for line in p.stdout:
        m = re.search(r'\[download\]\s+([\d.]+)%', line)
        if m:
            PROG['pct'] = float(m.group(1)) / 100
        tail = (tail + [line.strip()])[-5:]
    if p.wait():
        raise RuntimeError(tail[-1] if tail else 'download failed')


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout).strip().splitlines()[-1] if (p.stderr or p.stdout) else 'failed')
    return p.stdout


# ---------- steps ----------
def download(vid, d):
    wav = d / 'audio.wav'
    if wav.exists():
        return wav
    run_progress([str(VENV_BIN / 'yt-dlp'), '--no-playlist', '-f', 'bestaudio', '--ffmpeg-location', ffmpeg(),
         '-x', '--audio-format', 'wav', '--postprocessor-args', 'ffmpeg:-ac 2 -ar 44100',
         '-o', str(d / 'audio.%(ext)s'), f'https://www.youtube.com/watch?v={vid}'])
    return wav


def trim(d, maxdur):
    """Long videos (vlogs): keep only the first maxdur seconds, so splitting and Whisper stay quick."""
    if not maxdur:
        return
    import soundfile as sf
    wav = d / 'audio.wav'
    if sf.info(str(wav)).duration <= maxdur + 1:
        return
    full = d / 'audio_full.wav'
    wav.rename(full)
    run([ffmpeg(), '-y', '-loglevel', 'error', '-i', str(full), '-t', str(maxdur), '-c', 'copy', str(wav)])


def own_subs(vid, d):
    """The video's own (human-made) English subtitles, or None."""
    for f in d.glob('subs*.json3'):
        f.unlink()
    try:
        run([str(VENV_BIN / 'yt-dlp'), '-q', '--skip-download', '--write-subs', '--sub-langs', 'en.*,en',
             '--sub-format', 'json3', '-o', str(d / 'subs'), f'https://www.youtube.com/watch?v={vid}'])
    except Exception:
        return None
    files = sorted(d.glob('subs*.json3'), key=lambda f: (not f.name.startswith('subs.en.'), f.name))
    if not files:
        return None
    ev = json.loads(files[0].read_text()).get('events', [])
    out = []
    for e in ev:
        t = ''.join(s.get('utf8', '') for s in e.get('segs') or []).replace('\n', ' ').strip()
        t = re.sub(r'\s+', ' ', re.sub(r'^>>\s*', '', t))
        if not t or 'dDurationMs' not in e:
            continue
        s = e['tStartMs'] / 1000
        out.append({'s': round(s, 2), 'e': round(s + e['dDurationMs'] / 1000, 2), 'text': t})
    return out or None


SEP = None


def separate(d):
    voc, bg = d / 'voices.m4a', d / 'bg.m4a'
    if voc.exists() and bg.exists():
        return
    global SEP
    from audio_separator.separator import Separator
    if SEP is None:
        SEP = Separator(model_file_dir=str(MODELS), output_dir=str(d), output_format='WAV', log_level=40,
                        mdxc_params={'segment_size': 256, 'override_model_segment_size': False, 'batch_size': None, 'overlap': 2, 'pitch_shift': 0})
        SEP.load_model(VOCAL_MODEL)
    SEP.output_dir = str(d)
    SEP.model_instance.output_dir = str(d)
    files = SEP.separate(str(d / 'audio.wav'))
    for f in files:
        f = Path(f) if Path(f).is_absolute() else d / f
        target = voc if '(Vocals)' in f.name else bg
        run([ffmpeg(), '-y', '-loglevel', 'error', '-i', str(f), '-c:a', 'aac', '-b:a', '160k', str(target)])
        if target == voc:
            shutil.move(str(f), d / 'voices.wav')
        else:
            f.unlink()


def words_of(d):
    cache = d / 'words.json'
    if cache.exists():
        return json.loads(cache.read_text())
    import mlx_whisper
    r = mlx_whisper.transcribe(str(d / 'voices.wav'), path_or_hf_repo=WHISPER, language='en',
                               word_timestamps=True, condition_on_previous_text=False, verbose=False)
    segs = [{'s': s['start'], 'e': s['end'], 'text': s['text'].strip(),
             'w': [{'s': w['start'], 'e': w['end'], 't': w['word'].strip()} for w in s.get('words', [])]}
            for s in r['segments'] if s['text'].strip()]
    cache.write_text(json.dumps(segs))
    return segs


norm = lambda t: re.sub(r"[^a-z0-9']", '', t.lower())


HALLU = re.compile(r"^(?:[\[(]?(the end|thanks for watching|thank you for watching|subtitles by.*|♪+|laughter|applause|audience laughs|music)[\])]?\W*)+$", re.I)
AUD = re.compile(r"^\W*(laughter|applause|cheering|cheers|music)\W*$", re.I)  # Whisper's word for the audience, not a voice
WEAK = re.compile(r"^(you|thank you|oh|bye)\W*$", re.I)  # only dropped when alone in a long silence


def plain(l):
    """Caption markup out of the text: <i> tags, music notes, a "MARY:" speaker label. Word times stay in step."""
    if not re.search(r'<|♪|^[A-Z][A-Z .]+: ', l['text']):
        return l
    toks = l['text'].split()
    ws = l.get('w') if len(l.get('w') or []) == len(toks) else None
    n = len(m[0].split()) if (m := re.match(r"^[A-Z][A-Z .]+: ", l['text'])) else 0
    keep = [(re.sub(r'</?\w+>|♪', '', t), i) for i, t in enumerate(toks) if i >= n]
    keep = [(t, i) for t, i in keep if t]
    r = {**l, 'text': ' '.join(t for t, _ in keep)}
    if ws:
        r['w'] = [ws[i] for _, i in keep]
    return r


def sentence_case(t, start=True):
    parts = re.split(r'(\([^)]*\))', t)  # a tag in brackets keeps its own case
    low = ''.join(x if x.startswith('(') else x.lower() for x in parts)
    low = re.sub(r"\bi\b(?=$|[\s,.!?'])", 'I', low)
    low = re.sub(r'([.!?]["”]?\s+|[,:]\s+["“])([a-z])', lambda m: m[1] + m[2].upper(), low)
    return re.sub(r'^(\W*)([a-z])', lambda m: m[1] + m[2].upper(), low) if start else low


def tidy_lines(lines):
    """Clean what Whisper and subtitles leave: credits Whisper hears in music, "T -Rex" / "1 .21" spacing,
    and caption tags like "(Gingy coughs)" that name the speaker inside the sound."""
    out, joined = [], []
    for l in lines:
        l = plain(l)
        if not l['text']:
            continue
        pv = joined[-1] if joined else None
        if pv and re.search(r'\b(Mr|Mrs|Ms|Dr|St)\.$', pv['text']) and l['s'] - pv['e'] < 1:  # "Mr." is not the end of a sentence
            m = {**pv, 'e': l['e'], 'text': pv['text'] + ' ' + l['text']}
            if pv.get('w') and l.get('w'):
                m['w'] = pv['w'] + l['w']
            joined[-1] = m
        else:
            joined.append(l)
    lines = joined
    shout = ''.join(re.sub(r'\([^)]*\)', '', l['text']) for l in lines)
    if sum(c.isupper() for c in shout) > 4 * sum(c.islower() for c in shout):  # TV captions in ALL CAPS
        lines = [{**l, 'text': sentence_case(l['text'], not i or bool(re.search(r'[.!?"”)]$', lines[i - 1]['text'])))} for i, l in enumerate(lines)]
    for i, l in enumerate(lines):
        t = l['text'].strip()
        if re.match(r'^-\s+\S', t):  # "- Who are you?": a caption's speaker dash
            t = re.sub(r'^-\s+', '', t)
            if l.get('w') and len(l['w']) == len(t.split()) + 1:
                l = {**l, 'w': l['w'][1:]}
        if HALLU.match(t) or re.fullmatch(r'[\[(][^\])]*\bmusic\b[^\])]*[\])]', t, re.I):  # [tense music]: score, not a sound to dub
            continue
        if WEAK.match(t):
            pe = lines[i - 1]['e'] if i else -99
            ns = lines[i + 1]['s'] if i + 1 < len(lines) else 1e9
            if l['s'] - pe > 2.5 and ns - l['e'] > 2.5:
                continue
        t = re.sub(r'(\w) -(\w)', r'\1-\2', t)
        t = re.sub(r'(\d) ([.,])(\d)', r'\1\2\3', t)
        t = re.sub(r'^\(([A-Z][\w.]*) (\w+)\)$', r'(\2)', t)
        if re.match(r'^\([A-Z][\w.]*\)\s+\S', t):  # "(Amy) Old news.": the speaker tag, not a sound
            t = re.sub(r'^\([A-Z][\w.]*\)\s+', '', t)
            if l.get('w') and len(l['w']) == len(t.split()) + 1:
                l = {**l, 'w': l['w'][1:]}
        t = re.sub(r'^\[[A-Z][\w.]*\]\s+(?=\S)', '', t)  # "[Russell] Snipe!": the speaker tag, not a sound
        out.extend(split_long({**l, 'text': t}))
    return out


def split_long(l, most=9., pause=.9, least=3):
    """A subtitle line that runs long (a slow speaker, pauses between phrases) is split at its longest pause,
    again until every piece fits, so nobody has to read 15 s of text in one take. Pieces keep 3+ words."""
    ws, toks = l.get('w') or [], l['text'].split()
    if l['e'] - l['s'] <= most or len(ws) != len(toks) or len(ws) < 2 * least:
        return [l]
    # aligned words often run end-to-start, so a pause shows as a long step between word starts
    gap = lambda i: max(ws[i][0] - ws[i - 1][1], ws[i][0] - ws[i - 1][0] - .5)
    i = max(range(least, len(ws) - least + 1), key=gap)
    if gap(i) < pause:
        return [l]
    a = {**l, 'e': ws[i - 1][1], 'text': ' '.join(toks[:i]), 'w': ws[:i]}
    b = {**l, 's': ws[i][0], 'text': ' '.join(toks[i:]), 'w': ws[i:]}
    return split_long(a, most, pause, least) + split_long(b, most, pause, least)


def lines_from_whisper(segs):
    """Whisper segments -> lines: one sentence per line (a quick back-and-forth between two people is
    usually two sentences in one Whisper segment), also split at long pauses, and at commas when too long."""
    out = []
    for sg in segs:
        ws = sg['w']
        if not ws:
            continue
        cur = [ws[0]]
        for a, b in zip(ws, ws[1:]):
            long_ = cur[-1]['e'] - cur[0]['s'] > 6
            sentence = re.search(r'[.!?]$', a['t']) and cur[-1]['e'] - cur[0]['s'] >= .4
            if b['s'] - a['e'] > .6 or sentence or (long_ and re.search(r',$', a['t'])):
                out.append(cur)
                cur = []
            cur.append(b)
        out.append(cur)
    return [{'s': round(c[0]['s'], 2), 'e': round(c[-1]['e'], 2), 'text': ' '.join(w['t'] for w in c),
             'w': [[round(w['s'], 2), round(w['e'], 2)] for w in c]} for c in out if c]


def align(lines, segs):
    """Give every word of the subtitle lines a time, from Whisper's words (text may differ a little)."""
    ws = [w for sg in segs for w in sg['w']]
    if not ws:
        return lines
    hyp = [norm(w['t']) for w in ws]
    for ln in lines:
        toks = ln['text'].split(' ')
        lo, hi = ln['s'] - 1.0, ln['e'] + 1.0
        idx = [i for i, w in enumerate(ws) if w['e'] > lo and w['s'] < hi]
        times = [None] * len(toks)
        if idx:
            sm = difflib.SequenceMatcher(a=[norm(t) for t in toks], b=[hyp[i] for i in idx], autojunk=False)
            for bl in sm.get_matching_blocks():
                for k in range(bl.size):
                    w = ws[idx[bl.b + k]]
                    times[bl.a + k] = [w['s'], w['e']]
        # keep only matches that move forward in time (drop stray far-off matches)
        last = -1e9
        for i, t in enumerate(times):
            if t:
                if t[0] < last - .05 or t[0] > ln['e'] + .8 or t[1] < ln['s'] - .8:
                    times[i] = None
                else:
                    last = t[0]
        known = [i for i, t in enumerate(times) if t]
        s0, e0 = ln['s'], ln['e']
        if len(known) >= max(1, len(toks) // 3):  # trust the voice: line starts/ends where the words do
            if known[0] == 0:
                ln['s'] = round(times[0][0], 2)
            if known[-1] == len(toks) - 1:
                ln['e'] = round(times[-1][1], 2)
        # fill the gaps evenly between known neighbours
        n = len(toks)
        for i in range(n):
            if times[i]:
                continue
            a = max([j for j in range(i) if times[j]], default=None)
            b = min([j for j in range(i + 1, n) if times[j]], default=None)
            t0 = times[a][1] if a is not None else ln['s']
            t1 = times[b][0] if b is not None else ln['e']
            ga = a if a is not None else -1
            gb = b if b is not None else n
            step = max(.01, (t1 - t0) / (gb - ga - 1))
            times[i] = [t0 + (i - ga - 1) * step, t0 + (i - ga) * step]
        if ln['e'] - ln['s'] < .15:  # bad match: keep the subtitle's own times
            ln['s'], ln['e'] = s0, e0
        ln['w'] = [[round(min(max(x, ln['s']), ln['e']), 2), round(min(max(y, ln['s']), ln['e']), 2)] for x, y in times]
    return lines


_LOUD = {}


def loudness(d):
    """Voices-stem loudness in dB every 50 ms (cached per video)."""
    if d.name not in _LOUD:
        import numpy as np, soundfile as sf
        x, sr = sf.read(str(d / 'voices.wav'), dtype='float32')
        if x.ndim > 1:
            x = x.mean(1)
        hop = int(sr * .05)
        n = len(x) // hop
        _LOUD[d.name] = 20 * np.log10(np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
    return _LOUD[d.name]


_AST, _ECAPA = {}, {}
VOICE_MIN = .15  # a wordless piece must sound this human (AudioSet voice score) to become a line
# AudioSet labels for human voice sounds, and the stage direction the script shows for each
VOICE_TAGS = [('(laughs)', ('Laughter', 'Belly laugh', 'Chuckle, chortle', 'Giggle', 'Snicker', 'Baby laughter')),
              ('(screams)', ('Screaming', 'Shout', 'Yell', 'Battle cry', 'Children shouting')),
              ('(gasps)', ('Gasp',)), ('(sighs)', ('Sigh',)), ('(grunts)', ('Grunt', 'Groan')),
              ('(cries)', ('Crying, sobbing', 'Whimper', 'Wail, moan')), ('(coughs)', ('Cough', 'Throat clearing')),
              ('(hums)', ('Humming',)), ('(whistles)', ('Whistling',)), ('(…)', ('Speech', 'Male speech, man speaking',
              'Female speech, woman speaking', 'Child speech, kid speaking', 'Conversation', 'Babbling'))]


def wav16(d, name):
    key = (d.name, name)
    if key not in _AST:
        import soundfile as sf, soxr
        f = d / name
        if f.suffix != '.wav':
            raw = subprocess.run([ffmpeg(), '-loglevel', 'error', '-i', str(f), '-ac', '1', '-ar', '16000', '-f', 'wav', '-'],
                                 capture_output=True, check=True).stdout
            import io
            x, sr = sf.read(io.BytesIO(raw), dtype='float32')
        else:
            x, sr = sf.read(str(f), dtype='float32', always_2d=True)
            x = soxr.resample(x.mean(1), sr, 16000)
        _AST[key] = x
    return _AST[key]


def tagger():
    """Sound-event model (AudioSet). Optional: None if transformers is missing."""
    if 'm' not in _ECAPA:
        try:
            os.environ.setdefault('HF_HOME', str(MODELS / 'hf'))
            import torch
            from transformers import AutoFeatureExtractor, ASTForAudioClassification
            name = 'MIT/ast-finetuned-audioset-10-10-0.4593'
            fe, mod = AutoFeatureExtractor.from_pretrained(name), ASTForAudioClassification.from_pretrained(name).eval()
            ids = [(tag, [mod.config.label2id[l] for l in labs if l in mod.config.label2id]) for tag, labs in VOICE_TAGS]

            def tag(x):
                with torch.no_grad():
                    p = torch.sigmoid(mod(**fe(x, sampling_rate=16000, return_tensors='pt')).logits[0])
                return [(t, float(p[i].max())) for t, i in ids]
            _ECAPA['m'] = tag
        except Exception:
            traceback.print_exc()
            _ECAPA['m'] = None
    return _ECAPA['m']


def voiceprints():
    if 'e' not in _ECAPA:
        try:
            from speechbrain.inference.speaker import EncoderClassifier
            _ECAPA['e'] = EncoderClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', savedir=str(MODELS / 'ecapa'),
                                                         run_opts={'device': 'cpu'})
        except Exception:
            _ECAPA['e'] = None
    return _ECAPA['e']


def gaps(d, lines, pad=3.0):
    """Every human voice sound in the scene that no script line covers: laughs, gasps, grunts, unscripted words.

    Looks from pad seconds before the first line to pad seconds after the last one, in the voices stem
    and (with the sound-event model) in the music+SFX stem, where the splitter sometimes puts laughs and screams.
    Returns [{s, e, text, r?, bg?}]: text is the Whisper words heard there, else a stage direction like (laughs);
    r is the role whose voice it sounds like; bg marks a sound that lives in the music+SFX stem."""
    import numpy as np
    if not lines:
        return []
    db = loudness(d)
    a0, z0 = max(0, min(l['s'] for l in lines) - pad), min(len(db) * .05, max(l['e'] for l in lines) + pad)  # never past the end of the audio
    k0, k1 = int(a0 / .05), min(len(db), int(z0 / .05))
    if k1 <= k0:
        return []
    thr = float(np.clip(np.percentile(db[k0:k1], 95) - 18, -46, -36))
    covered = sorted((l['s'] - .1, l['e'] + .1) for l in lines)
    free = lambda t: not any(a <= t <= b for a, b in covered)
    found = []
    k = k0
    while k < k1:  # hysteresis: start on a loud frame, grow both ways while still audible
        if db[k] > thr and free(k * .05 + .025):
            a = k
            while a - 1 >= k0 and db[a - 1] > thr - 20 and free((a - 1) * .05 + .025):
                a -= 1
            z, quiet = k, 0
            while z + 1 < k1 and free((z + 1) * .05 + .025) and quiet < 7:
                z += 1
                quiet = 0 if db[z] > thr - 20 else quiet + 1
            z -= quiet
            found.append([a * .05, (z + 1) * .05, float(db[a:z + 1].max()), False])
            k = z + 1
        else:
            k += 1
    tag = tagger()
    if tag:  # voice sounds the splitter left in the music+SFX stem
        bgx = wav16(d, 'bg.m4a')
        hot = []
        for t in np.arange(a0, z0 - .5, .5):
            if not free(t + .5):
                continue
            w = bgx[int(t * 16000):int((t + 1) * 16000)]
            if len(w) < 4000:  # the music stem can end a little before the voices stem
                continue
            sc = dict(tag(np.pad(w, (0, max(0, 16000 - len(w))))))
            if max(v for t2, v in sc.items() if t2 != '(…)') > .3:
                hot.append(t)
        for t in hot:
            if found and found[-1][3] and t <= found[-1][1]:
                found[-1][1] = t + 1
            else:
                found.append([t, t + 1, 0., True])
    words = [w for sg in (json.loads((d / 'words.json').read_text()) if (d / 'words.json').exists() else []) for w in sg['w']]
    # Whisper's clock can run a little apart from the subtitles: drop words that belong to a script line next to them
    near = lambda w: [l for l in lines if l['s'] - .6 <= w['s'] and w['e'] <= l['e'] + .6]
    words = [w for w in words if not any(norm(w['t']) and norm(w['t']) in [norm(x) for x in l['text'].split()] for l in near(w))]
    vox = wav16(d, 'voices.wav')
    enc = voiceprints()
    prints = {}
    if enc is not None:  # one voiceprint per role, from that role's own lines
        import torch
        emb = lambda x: (lambda e: e / np.linalg.norm(e))(enc.encode_batch(torch.tensor(x)[None]).squeeze().numpy())
        by = {}
        for l in lines:
            if l['e'] - l['s'] >= .5 and l.get('r') and l['r'].lower() != 'sfx':
                by.setdefault(l['r'], []).append(emb(vox[int(l['s'] * 16000):int(l['e'] * 16000)]))
        prints = {r: (lambda m: m / np.linalg.norm(m))(np.mean(v, 0)) for r, v in by.items()}
    # cut finer: the words Whisper heard become one piece, the wordless rest (a laugh after "Uh...") its own
    pieces = []
    for s, e, pk, inbg in sorted(found):
        if e - s < .25 or (not inbg and pk < thr + 6):
            continue
        ws = [w for w in words if s <= (w['s'] + w['e']) / 2 <= e]
        if ws and all(AUD.match(w['t']) for w in ws):  # the studio audience laughing: nobody's line
            continue
        ws = [w for w in ws if not AUD.match(w['t'])]
        if not ws or inbg:
            pieces.append((s, e, '', inbg))
            continue
        a, z = max(s, min(w['s'] for w in ws)), min(e, max(w['e'] for w in ws))
        if a - s >= .4:
            pieces.append((s, a, '', inbg))
        pieces.append((a if a - s >= .4 else s, z if e - z >= .4 else e, ' '.join(w['t'] for w in ws), inbg))
        if e - z >= .4:
            pieces.append((z, e, '', inbg))
    res = []
    for s, e, txt, inbg in pieces:
        src = bgx if inbg else vox
        clip = src[int(s * 16000):int(e * 16000)]
        if len(clip) < 1600:
            continue
        if not txt and tag:  # 1 s windows every 0.25 s; the first sound in VOICE_TAGS order that shows up clearly wins
            top = {}
            for t in np.arange(0, max(.01, len(clip) / 16000 - .75), .25):
                w = clip[int(t * 16000):int(t * 16000) + 16000]
                for t2, v in tag(np.pad(w, (0, max(0, 16000 - len(w))))):
                    top[t2] = max(top.get(t2, 0), v)
            txt = next((t2 for t2, _ in VOICE_TAGS if t2 != '(…)' and top.get(t2, 0) >= .15), '(…)')
            vs = max(top.values()) if top else 1
            if vs < VOICE_MIN:  # nothing human in it: an SFX that leaked into the voices stem
                continue
        g = {'s': round(s, 2), 'e': round(e, 2), 'text': txt}
        if inbg:
            g['bg'] = 1
        if prints and txt and not txt.startswith('(') and e - s >= .3:  # words: voiceprints work
            g['r'] = whose(emb, prints, clip)
        res.append(g)
    return resolve(res, lines, words, emb if prints else None, prints, vox, a0, z0)


def whose(emb, prints, clip, need=.25):
    import numpy as np
    v = emb(np.pad(clip, (0, max(0, 8000 - len(clip)))))
    sims = sorted(((float(v @ p), r) for r, p in prints.items()), reverse=True)
    if sims[0][0] >= need and (len(sims) == 1 or sims[0][0] - sims[1][0] >= .1):
        return sims[0][1]
    return None


def resolve(res, lines, words, emb, prints, vox, a0, z0):
    """Give every piece a role. Voiceprints fail on laughs and gasps (they score ~0 against anyone),
    so a wordless sound goes to whoever speaks closest to it: the voice right before or right after,
    taking the nearer one. Speech just outside the scene counts too ("Master Shifu!" before a laugh).
    'sure' is set when that voice is within 0.4 s, or a voiceprint said so."""
    anchors = [(l['s'], l['e'], l['r']) for l in lines if l.get('r') and l['r'].lower() != 'sfx']
    if emb:  # Whisper speech in the 5 s around the scene, when its voice is clear enough
        near = {}
        for w in words:
            if (a0 - 5 <= w['s'] < a0 or z0 < w['e'] <= z0 + 5):
                near.setdefault(round(w['s']), []).append(w)
        for ws in near.values():
            a, z = min(w['s'] for w in ws), max(w['e'] for w in ws)
            if z - a >= .5 and not any(x['s'] <= a <= x['e'] for x in res):
                r = whose(emb, prints, vox[int(a * 16000):int(z * 16000)], need=.2)
                if r:
                    anchors.append((a, z, r))
    for g in res:
        if g.get('r'):
            g['sure'] = 1
    for g in sorted(res, key=lambda x: x['s']):  # left to right, so a laugh after a resolved "Uh..." follows it
        if g.get('r'):
            continue
        known = anchors + [(x['s'], x['e'], x['r']) for x in res if x.get('r') and x is not g]
        prev = max((a for a in known if a[1] <= g['s'] + .05), key=lambda a: a[1], default=None)
        nxt = min((a for a in known if a[0] >= g['e'] - .05), key=lambda a: a[0], default=None)
        gp = g['s'] - prev[1] if prev else 1e9
        gn = nxt[0] - g['e'] if nxt else 1e9
        if min(gp, gn) < 1e9:
            g['r'] = prev[2] if gp <= gn else nxt[2]
            if min(gp, gn) <= .4:
                g['sure'] = 1
    return res


SPK_THR, SPK_SMALL = .15, .05  # tuned on 4 clips: fewer split-up voices, same accuracy on Kung Fu Panda
def speakers(d, lines):
    """Guess who speaks each line from voice fingerprints. Optional: skipped if speechbrain is missing."""
    try:
        import numpy as np, soundfile as sf, torch
        from speechbrain.inference.speaker import EncoderClassifier
    except Exception:
        return False
    enc = EncoderClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', savedir=str(MODELS / 'ecapa'),
                                         run_opts={'device': 'cpu'})
    audio, sr = sf.read(str(d / 'voices.wav'), always_2d=True)
    audio = audio.mean(1)
    import soxr
    wav16 = soxr.resample(audio.astype('float32'), sr, 16000)
    embs, ok = [], []
    for i, ln in enumerate(lines):
        a, b = int(ln['s'] * 16000), int(ln['e'] * 16000)
        if b - a < 8000:
            continue
        e = enc.encode_batch(torch.tensor(wav16[a:b])[None]).squeeze().numpy()
        embs.append(e / np.linalg.norm(e))
        ok.append(i)
    if not embs:
        return False
    # agglomerative clustering, cosine similarity, average linkage
    cl = [[k] for k in range(len(embs))]
    E = np.array(embs)
    sim = lambda A, B: float(np.mean(E[A] @ E[B].T))
    while len(cl) > 1:
        best, pair = -1, None
        for x in range(len(cl)):
            for y in range(x + 1, len(cl)):
                s = sim(cl[x], cl[y])
                if s > best:
                    best, pair = s, (x, y)
        if best < SPK_THR:  # measured on Kung Fu Panda: same voice ~.33, different ~.05
            break
        x, y = pair
        cl[x] += cl.pop(y)
    # a voice that shouts in one line and whispers in the next splits into small groups: fold each group
    # of one or two lines into the closest bigger group when it is at least a little alike
    big = lambda c: sum(lines[ok[k]]['e'] - lines[ok[k]]['s'] for k in c) >= 6
    changed = True
    while changed and len(cl) > 1:
        changed = False
        for x in sorted(range(len(cl)), key=lambda i: len(cl[i])):
            if big(cl[x]):
                continue
            cand = [(sim(cl[x], cl[y]), y) for y in range(len(cl)) if y != x and big(cl[y])]
            if cand:
                s_, y = max(cand)
                if s_ >= SPK_SMALL:
                    cl[y] += cl[x]
                    del cl[x]
                    changed = True
                    break
    order = sorted(cl, key=lambda c: min(ok[k] for k in c))
    lab = {}
    for n, c in enumerate(order):
        for k in c:
            lab[ok[k]] = n
    for i, ln in enumerate(lines):
        if i in lab:
            ln['sp'] = lab[i]
    # too short to tell ("What?"): turn-taking. Squeezed between two lines of one voice, it is the other
    # person cutting in, so the last different voice before it; otherwise the voice right next to it.
    for i, ln in enumerate(lines):
        if 'sp' in ln:
            continue
        pv = next((j for j in range(i - 1, -1, -1) if 'sp' in lines[j]), None)
        nx = next((j for j in range(i + 1, len(lines)) if j in lab), None)
        if pv is not None and nx is not None and lines[pv]['sp'] == lines[nx]['sp'] \
                and ln['s'] - lines[pv]['e'] < 1.2 and lines[nx]['s'] - ln['e'] < 1.2:
            same = lines[pv]['sp']
            ln['sp'] = next((lines[j]['sp'] for j in range(pv, -1, -1) if lines[j].get('sp', same) != same), same)
        elif pv is not None and (nx is None or ln['s'] - lines[pv]['e'] <= lines[nx]['s'] - ln['e']):
            ln['sp'] = lines[pv]['sp']
        else:
            ln['sp'] = lab[nx] if nx is not None else 0
    return True


def process(job):
    vid = job['vid']
    d = CACHE / vid
    d.mkdir(parents=True, exist_ok=True)
    res = d / 'result.json'
    if res.exists() and not job.get('fresh'):
        old = json.loads(res.read_text())
        job['title'] = old.get('title', '')
        if old.get('v') == VERSION:
            job.update(state='done', step='done', result=old)
            return
    watch_bars()
    # how much of the whole job each step is: the split is the slow one
    span = {'download': (0, .12), 'subs': (.12, .14), 'separate': (.14, .78), 'whisper': (.78, .93), 'speakers': (.93, .99)}

    def step(s):
        PROG.update(bar=None, pct=None)
        job.update(step=s, span=span.get(s, (0, 0)), pct=round(span.get(s, (0, 0))[0] * 100))
    step('download')
    if not job.get('title'):  # shown on the game's scanning card while the rest runs
        try:
            job['title'] = run([str(VENV_BIN / 'yt-dlp'), '--skip-download', '--no-playlist', '--print', 'title',
                                f'https://www.youtube.com/watch?v={vid}']).strip().splitlines()[-1][:120]
        except Exception:
            pass
    download(vid, d)
    trim(d, job.get('maxdur'))
    step('subs'); own = own_subs(vid, d)
    step('separate'); separate(d)
    step('whisper'); segs = words_of(d)
    lines = align(own, segs) if own else lines_from_whisper(segs)
    lines = tidy_lines(lines)
    step('speakers')
    try:
        sp = speakers(d, lines)
    except Exception:
        traceback.print_exc()
        sp = False
    result = {'vid': vid, 'title': job.get('title', ''), 'source': 'subs' if own else 'whisper', 'speakers': sp, 'lines': lines,
              'voices': f'/files/{vid}/voices.m4a', 'bg': f'/files/{vid}/bg.m4a', 'v': VERSION}
    res.write_text(json.dumps(result))
    job.update(state='done', step='done', pct=100, result=result)


def worker(job):
    with WORK:
        job['state'] = 'running'
        try:
            process(job)
        except Exception as e:
            traceback.print_exc()
            job.update(state='error', error=str(e)[:300])


# ---------- http ----------
class H(BaseHTTPRequestHandler):
    def cors(self):
        o = self.headers.get('Origin')
        if o in ORIGINS:
            self.send_header('Access-Control-Allow-Origin', o)
            self.send_header('Vary', 'Origin')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
            self.send_header('Access-Control-Allow-Private-Network', 'true')

    def allowed(self):
        o = self.headers.get('Origin')
        return o is None or o in ORIGINS

    def send_json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.cors()
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_OPTIONS(self):
        self.send_response(204 if self.allowed() else 403)
        self.cors()
        self.end_headers()

    def do_GET(self):
        if not self.allowed():
            return self.send_json(403, {'error': 'origin'})
        p = self.path.split('?')[0]
        if p == '/health':
            return self.send_json(200, {'ok': True, 'v': VERSION})
        m = re.fullmatch(r'/jobs/([0-9a-f]{12})', p)
        if m:
            j = JOBS.get(m.group(1))
            if not j:
                return self.send_json(404, {'error': 'job'})
            out = {k: v for k, v in j.items() if k != 'span'}
            if j['state'] == 'running' and j.get('span'):  # live percentage of the whole job
                a, b = j['span']
                out['pct'] = round(100 * (a + (b - a) * (step_pct() or 0)))
            return self.send_json(200, out)
        m = re.fullmatch(r'/files/([\w-]{11})/(voices|bg)\.m4a', p)
        if m:
            f = CACHE / m.group(1) / f'{m.group(2)}.m4a'
            if not f.exists():
                return self.send_json(404, {'error': 'file'})
            b = f.read_bytes()
            self.send_response(200)
            self.cors()
            self.send_header('Content-Type', 'audio/mp4')
            self.send_header('Content-Length', str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return
        self.send_json(404, {'error': 'path'})

    def do_POST(self):
        if not self.allowed():
            return self.send_json(403, {'error': 'origin'})
        if self.path not in ('/jobs', '/align', '/gaps'):
            return self.send_json(404, {'error': 'path'})
        try:
            body = json.loads(self.rfile.read(min(int(self.headers.get('Content-Length', 0)), 400_000)) or b'{}')
        except Exception:
            return self.send_json(400, {'error': 'json'})
        vid = str(body.get('vid', ''))
        if not re.fullmatch(r'[\w-]{11}', vid):
            return self.send_json(400, {'error': 'vid'})
        if self.path in ('/align', '/gaps'):
            f = CACHE / vid / 'words.json'
            if not f.exists() or not (CACHE / vid / 'voices.wav').exists():
                return self.send_json(409, {'error': 'run a job for this video first'})
            lines = [{'r': str(l.get('r', ''))[:40], 's': float(l['s']), 'e': float(l['e']), 'text': str(l['text'])[:400]}
                     for l in body.get('lines', [])[:2000]]
            if self.path == '/gaps':
                with WORK:  # voice sounds the script misses, so every bit of the scene can be dubbed
                    found = gaps(CACHE / vid, lines)
                return self.send_json(200, {'gaps': found})
            return self.send_json(200, {'lines': align(lines, json.loads(f.read_text()))})  # time the words of a script
        for j in JOBS.values():
            if j['vid'] == vid and j['state'] in ('queued', 'running'):
                return self.send_json(200, j)
        job = {'id': uuid.uuid4().hex[:12], 'vid': vid, 'state': 'queued', 'step': 'queued', 'fresh': bool(body.get('fresh')), 'maxdur': float(body.get('maxdur') or 0)}
        JOBS[job['id']] = job
        threading.Thread(target=worker, args=(job,), daemon=True).start()
        self.send_json(200, job)

    def log_message(self, fmt, *a):
        if '/jobs/' not in (a[0] if a else ''):
            sys.stderr.write('%s\n' % (fmt % a))


if __name__ == '__main__':
    CACHE.mkdir(parents=True, exist_ok=True)
    ffmpeg()
    print(f'Pinky Echo station: http://127.0.0.1:{PORT}  (Ctrl+C to stop)', flush=True)
    ThreadingHTTPServer(('127.0.0.1', PORT), H).serve_forever()
