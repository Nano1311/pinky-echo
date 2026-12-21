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
VERSION = 1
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
    run([str(VENV_BIN / 'yt-dlp'), '-q', '--no-playlist', '-f', 'bestaudio', '--ffmpeg-location', ffmpeg(),
         '-x', '--audio-format', 'wav', '--postprocessor-args', 'ffmpeg:-ac 2 -ar 44100',
         '-o', str(d / 'audio.%(ext)s'), f'https://www.youtube.com/watch?v={vid}'])
    return wav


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
                               word_timestamps=True, condition_on_previous_text=False)
    segs = [{'s': s['start'], 'e': s['end'], 'text': s['text'].strip(),
             'w': [{'s': w['start'], 'e': w['end'], 't': w['word'].strip()} for w in s.get('words', [])]}
            for s in r['segments'] if s['text'].strip()]
    cache.write_text(json.dumps(segs))
    return segs


norm = lambda t: re.sub(r"[^a-z0-9']", '', t.lower())


def lines_from_whisper(segs):
    """Whisper segments -> lines, split at long pauses or sentence ends when too long."""
    out = []
    for sg in segs:
        ws = sg['w']
        if not ws:
            continue
        cur = [ws[0]]
        for a, b in zip(ws, ws[1:]):
            long_ = cur[-1]['e'] - cur[0]['s'] > 6
            if b['s'] - a['e'] > .6 or (long_ and re.search(r'[.!?,]$', a['t'])):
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
        if best < .2:  # measured on Kung Fu Panda: same voice ~.33, different ~.05
            break
        x, y = pair
        cl[x] += cl.pop(y)
    order = sorted(cl, key=lambda c: min(ok[k] for k in c))
    lab = {}
    for n, c in enumerate(order):
        for k in c:
            lab[ok[k]] = n
    for i, ln in enumerate(lines):
        if i in lab:
            ln['sp'] = lab[i]
        else:  # too short to tell: same as the nearest line before
            ln['sp'] = next((lines[j]['sp'] for j in range(i - 1, -1, -1) if 'sp' in lines[j]), 0)
    return True


def process(job):
    vid = job['vid']
    d = CACHE / vid
    d.mkdir(parents=True, exist_ok=True)
    res = d / 'result.json'
    if res.exists() and not job.get('fresh'):
        job.update(state='done', step='done', result=json.loads(res.read_text()))
        return
    step = lambda s: job.update(step=s)
    step('download'); download(vid, d)
    step('subs'); own = own_subs(vid, d)
    step('separate'); separate(d)
    step('whisper'); segs = words_of(d)
    lines = align(own, segs) if own else lines_from_whisper(segs)
    step('speakers')
    try:
        sp = speakers(d, lines)
    except Exception:
        traceback.print_exc()
        sp = False
    result = {'vid': vid, 'source': 'subs' if own else 'whisper', 'speakers': sp, 'lines': lines,
              'voices': f'/files/{vid}/voices.m4a', 'bg': f'/files/{vid}/bg.m4a', 'v': VERSION}
    res.write_text(json.dumps(result))
    job.update(state='done', step='done', result=result)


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
            return self.send_json(200, j) if j else self.send_json(404, {'error': 'job'})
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
        if self.path not in ('/jobs', '/align'):
            return self.send_json(404, {'error': 'path'})
        try:
            body = json.loads(self.rfile.read(min(int(self.headers.get('Content-Length', 0)), 400_000)) or b'{}')
        except Exception:
            return self.send_json(400, {'error': 'json'})
        vid = str(body.get('vid', ''))
        if not re.fullmatch(r'[\w-]{11}', vid):
            return self.send_json(400, {'error': 'vid'})
        if self.path == '/align':  # time the words of a script the player already has
            f = CACHE / vid / 'words.json'
            if not f.exists():
                return self.send_json(409, {'error': 'run a job for this video first'})
            lines = [{'r': str(l.get('r', ''))[:40], 's': float(l['s']), 'e': float(l['e']), 'text': str(l['text'])[:400]}
                     for l in body.get('lines', [])[:2000]]
            return self.send_json(200, {'lines': align(lines, json.loads(f.read_text()))})
        for j in JOBS.values():
            if j['vid'] == vid and j['state'] in ('queued', 'running'):
                return self.send_json(200, j)
        job = {'id': uuid.uuid4().hex[:12], 'vid': vid, 'state': 'queued', 'step': 'queued', 'fresh': bool(body.get('fresh'))}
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
