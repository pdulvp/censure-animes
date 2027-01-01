#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
detect_cuts.py — find segments where the French dub track (a:0) actually contains
the original Japanese audio (undubbed splices), and write the censored
timestamps to a JSON file (start/stop pairs, ready to build an XSPF cutlist).

Works on videos with 2 audio streams: a:0 = French dub (target), a:1 = Japanese
original (reference). The detection is pure cross-correlation: in spliced
regions both streams carry the SAME scene (different recording), so the
normalized cross-correlation rises above the "different content" noise floor.
A second coarse pass with a 4 s probe catches splices shorter than the main
8 s probe, which the long probe can never fully contain. A third pass with
a 1 s probe catches fragmentary splices (same scene, different edit) that
only match in ~1 s fragments and so never align longer probes.
Boundaries are then refined with a 1 s probe at 0.25 s steps, and
micro-refined at 0.10 s steps with noise-floor extrapolation of the
correlation ramp, so each cut lands within ~0.1 s of the true splice edge.

Usage:
  python3 detect_cuts.py "01x003 - Le nuage supersonique se Tortue Géniale.avi"
  python3 detect_cuts.py "/mnt/Animes/Dragon Ball"
      (folder: process every video recursively, in path order; videos that
      already have a <video>.cuts.json beside them are skipped — use
      --force to reprocess them)

Options:
  --target a:0        stream to inspect (default a:0, the French dub)
  --ref    a:1        reference stream, the Japanese original (default a:1)
  --margin 0.5        seconds added around each detected cut (default 0.5)
  --out FILE          JSON output path (default: <video>.cuts.json next to video)
  --no-whisper        skip whisper language/speech confirmation even if available
  --models-dir DIR    model cache dir for faster-whisper
  --coarse-th 0.20    coarse-scan correlation threshold (8 s probe)
  --fine-th   0.15    fine boundary threshold (4 s probe, q fallback path)
  --ncc-th  0.55      NCC threshold of the fine/refine/micro stages
  --skip-review       also skip "needs-review" regions from "kept" (default:
                      they stay in "kept", i.e. are not cut; they are often
                      shared music, so cutting them would skip music too)
  --force             folder mode: reprocess videos that already have a .cuts.json

Requires : ffmpeg + ffprobe in PATH, python3 with numpy.
Optional : faster-whisper (confirms segments are Japanese speech, not music).
           If ./pylibs and/or ./models exist next to this script, they are
           used automatically (bundled environment, no PYTHONPATH needed).

Output JSON:
  {
    "video": "...",
    "video_duration_s": ...,
    "target_stream": "a:0",
    "reference_stream": "a:1",
    "stream_roles": "auto-checked (whisper)" | "assumed (a:0=fr, a:1=ja)",
    "skip_review": true | false,
    "censored":  [{"start": s, "stop": e, "status": "confirmed-japanese"}, ...],
    "needs_review": [{"start": s, "stop": e, "status": "needs-review", "note": ...}, ...],
    "kept":      [{"start": s, "stop": e}, ...]
                  # complement of "censored", plus "needs_review" when
                  # "skip_review" is true
  }
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from datetime import datetime

# Bundle environment: use ./pylibs and ./models that live next to this script,
# so no PYTHONPATH / pip install is required from the user.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_pylibs = os.path.join(_SCRIPT_DIR, "pylibs")
if os.path.isdir(_pylibs) and _pylibs not in sys.path:
    sys.path.insert(0, _pylibs)

import numpy as np

SR = 16000            # analysis sample rate
PROBE_COARSE = 8      # coarse probe length (s)
STRIDE_COARSE = 2     # coarse stride (s)
PROBE_COARSE2 = 4     # secondary coarse probe length (s): catches splices
                      # shorter than the coarse probe, which the long probe
                      # cannot fully contain and therefore never sees
THR_COARSE2 = 0.15    # secondary coarse threshold (q, 4 s probe)
PROBE_COARSE3 = 1     # tertiary coarse probe length (s): catches fragmentary
                      # splices (same scene, different edit) that only match
                      # in ~1 s fragments, so longer probes never align
STRIDE_COARSE3 = 2    # tertiary coarse stride (s)
THR_COARSE3 = 0.10    # tertiary coarse threshold (q, 1 s probe)
CTX = 30              # alignment search window, +/- s
PROBE_FINE = 4        # fine probe length (s)
PROBE_REFINE = 1      # boundary-refinement probe length (s)
STEP_REFINE = 0.25    # boundary-refinement step (s)
REFINE_WIN = 5        # refinement search window around each fine edge, +/- s
PROBE_MICRO = 1       # micro-refinement probe length (s)
STEP_MICRO = 0.10     # micro-refinement step (s)
MICRO_WIN = 0.30      # micro window around each refined edge, +/- s
MIN_REGION_S = 3      # discard regions shorter than this
THR_NCC = 0.55        # NCC threshold of the fine/refine/micro stages: proper
                      # normalized cross-correlation (per-lag normalized), 1 s
                      # probe. Loudness-independent: ~0.9+ for the same
                      # recording, <= ~0.5 for different content. Unlike q, it
                      # does not collapse on quiet splice tails next to loud
                      # passages, and peak picking cannot lock onto a loud
                      # wrong alignment.
NCC_RMS_MIN = 0.02    # NCC stages skip probes below this RMS: NCC normalizes
                      # away loudness, so near-silent probes (noise/dither)
                      # produce spurious high scores. Real quiet splice tails
                      # sit around RMS 0.03 and stay above this floor.


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def ffprobe_streams(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format",
         "-of", "json", path],
        check=True, capture_output=True, text=True).stdout
    data = json.loads(out)
    streams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    dur = float(data.get("format", {}).get("duration", 0.0))
    return streams, dur


def extract_wav(video, stream_index, tmpdir):
    out = os.path.join(tmpdir, f"stream_{stream_index}.wav")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", video,
         "-map", f"0:a:{stream_index}", "-ac", "1", "-ar", str(SR),
         "-f", "wav", out, "-y"],
        check=True, capture_output=True)
    return out


def load_wav(path):
    w = wave.open(path)
    n = w.getnframes()
    assert w.getframerate() == SR
    x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    return x


def xcorr_q(x, v):
    """FFT linear cross-correlation.
    Returns (k, q): k = position in x (samples) where v starts;
    q = normalized correlation at that peak."""
    n = 1
    while n < len(x) + len(v) - 1:
        n <<= 1
    c = np.fft.irfft(np.fft.rfft(x, n) * np.conj(np.fft.rfft(v, n)), n)
    L = len(v) - 1
    S = np.concatenate([c[n - L:][::-1], c[:len(x)]])
    j = int(np.argmax(S))
    return j - L, float(S[j] / (np.linalg.norm(v) * np.linalg.norm(x) + 1e-12))


def xcorr_ncc(x, v):
    """Proper normalized cross-correlation (NCC) over all full-overlap lags.

    Contrary to xcorr_q, each candidate alignment is normalized by the energy
    of the reference segment AT THAT LAG, not by the energy of the whole
    window: NCC(lag) = dot(v, x[lag:lag+len(v)]) / (||v|| * ||segment||).
    The score is therefore the true correlation coefficient, independent of
    loudness: ~0.9+ when both tracks carry the same recording (even quiet
    tails next to loud passages), <= ~0.5 for different content. Peak picking
    is done on NCC itself, so a loud but unrelated segment cannot win over a
    quiet true match. Returns (k, ncc): k = position in x where v starts.
    """
    if len(x) < len(v):
        return 0, 0.0
    n = 1
    while n < len(x) + len(v) - 1:
        n <<= 1
    c = np.fft.irfft(np.fft.rfft(x, n) * np.conj(np.fft.rfft(v, n)), n)
    m = len(x) - len(v) + 1
    dot = c[:m]                       # dot at lag k = c[k], no wraparound
    e = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    seg_e = e[len(v):len(v) + m] - e[:m]
    ncc = dot / (np.linalg.norm(v) * np.sqrt(seg_e) + 1e-12)
    j = int(np.argmax(ncc))
    return j, float(ncc[j])


def fmt(t):
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


# --------------------------------------------------------------------------
# scanning
# --------------------------------------------------------------------------
def coarse_scan(A, B, thr, verbose=True, probe=PROBE_COARSE, stride=STRIDE_COARSE):
    """probes of `probe` s, `stride` s stride. Returns raw times where q > thr
    (list of ints)."""
    hits = []
    pw = probe
    dur = min(len(A), len(B)) / SR
    t0 = time.time()
    for t in range(4, int(dur) - pw - 4, STRIDE_COARSE):
        a = A[int(t * SR):int(t * SR) + pw * SR]
        if np.sqrt(np.mean(a ** 2)) < 0.002:      # silent probe -> skip
            continue
        lo = max(0, int((t - CTX) * SR))
        hi = min(len(B), int((t + CTX) * SR))
        _, q = xcorr_q(B[lo:hi], a)
        if q > thr:
            hits.append(t)
        if verbose and t % 300 == 4:
            print(f"  coarse {fmt(t)}  ({time.time() - t0:.0f}s)", flush=True)
    if verbose:
        print(f"  coarse done in {time.time() - t0:.0f}s, "
              f"{len(hits)} windows above {thr}", flush=True)
    return hits


def merge_hits(hits, gap=6, span=PROBE_COARSE):
    """Merge hit times into (start, end) regions. gap: max seconds between hits
    to stay in one region; span: probe length used to extend each hit."""
    if not hits:
        return []
    regions = []
    for t in hits:
        s, e = t, t + span
        if regions and s <= regions[-1][1] + gap:
            regions[-1][1] = max(regions[-1][1], e)
        else:
            regions.append([s, e])
    return [(s, e) for s, e in regions if e - s >= MIN_REGION_S]


def merge_regions(regs, gap=6):
    """Merge a list of (start, end) regions, closing gaps <= gap, keeping
    only regions of at least MIN_REGION_S. Input need not be sorted."""
    if not regs:
        return []
    regs = sorted(regs)
    out = [list(regs[0])]
    for s, e in regs[1:]:
        if s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out if e - s >= MIN_REGION_S]


def fine_scan(A, B, lo, hi, thr, probe=PROBE_FINE):
    """`probe` s probe, 1 s step around a coarse region (+/-15 s margin).
    Returns (start, stop) of the region where q > thr, or None."""
    lo = max(0, int(lo) - 15)
    hi = min(min(len(A), len(B)) // SR, int(hi) + 15)
    edge_lo, edge_hi = None, None
    for t in range(lo, hi - probe):
        a = A[int(t * SR):int(t * SR) + probe * SR]
        if np.sqrt(np.mean(a ** 2)) < 0.002:
            continue
        lo2 = max(0, int((t - CTX) * SR))
        hi2 = min(len(B), int((t + CTX) * SR))
        _, q = xcorr_q(B[lo2:hi2], a)
        if q > thr:
            if edge_lo is None:
                edge_lo = t
            edge_hi = t + probe
    if edge_lo is None:
        return None
    return edge_lo, edge_hi


def fine_scan_ncc(A, B, lo, hi, thr, probe=PROBE_REFINE, gap=2, pad=3):
    """NCC fine scan: PROBE_REFINE s probe at 1 s steps over the coarse
    region (+/-15 s margin), scored with xcorr_ncc (loudness-independent, so
    quiet splice tails are seen). Hits are chained (gap <= `gap` s) and the
    chains touching the coarse region [lo, hi] (within `pad` s) define the
    result: (first chain start, last chain end + probe). Chaining matters:
    taking the first/last hit over the whole window would let a sensitive
    NCC probe grab a NEIGHBOURING region inside the +/-15 s margin.
    Returns None when no chain touches the coarse region (caller falls back
    to the q-based fine scan)."""
    orig_lo, orig_hi = int(lo), int(hi)
    lo = max(0, orig_lo - 15)
    hi = min(min(len(A), len(B)) // SR, orig_hi + 15)
    hits = []
    for t in range(lo, hi - probe):
        a = A[int(t * SR):int(t * SR) + probe * SR]
        if np.sqrt(np.mean(a ** 2)) < NCC_RMS_MIN:
            continue
        lo2 = max(0, int((t - CTX) * SR))
        hi2 = min(len(B), int((t + CTX) * SR))
        _, ncc = xcorr_ncc(B[lo2:hi2], a)
        if ncc > thr:
            hits.append(t)
    if not hits:
        return None
    clusters = []
    for t in hits:
        if clusters and t <= clusters[-1][1] + gap:
            clusters[-1][1] = t
        else:
            clusters.append([t, t])
    selected = [(a, b) for a, b in clusters
                if a <= orig_hi + pad and b + probe >= orig_lo - pad]
    if not selected:
        return None
    return min(a for a, _ in selected), max(b for _, b in selected) + probe


def refine_boundaries(A, B, s, e, fine_th):
    """Tighten the edges of a fine-scan region with a PROBE_REFINE s probe at
    STEP_REFINE s steps: 's' becomes the first probe position (within
    s +/- REFINE_WIN) whose q > thr, 'e' the last such position plus the
    probe length. q scales as sqrt(probe length), so the fine-scan threshold
    is scaled by sqrt(PROBE_REFINE / PROBE_FINE). When no probe in the window
    matches (spurious edge), the original edge is kept. This moves each cut
    boundary from ~1-3 s off the true splice edge to ~half a second."""
    thr = fine_th * math.sqrt(PROBE_REFINE / PROBE_FINE)
    dur = min(len(A), len(B)) / SR

    def _edge(t0, t1, side):
        t0 = max(0.0, t0)
        t1 = min(dur - PROBE_REFINE, t1)
        if t1 < t0:
            return None
        n = int(round((t1 - t0) / STEP_REFINE))
        ks = range(n, -1, -1) if side == "end" else range(n + 1)
        for k in ks:
            t = t0 + k * STEP_REFINE
            i = int(round(t * SR))
            a = A[i:i + PROBE_REFINE * SR]
            if len(a) < PROBE_REFINE * SR:
                continue
            if np.sqrt(np.mean(a ** 2)) < 0.002:      # silent probe -> skip
                continue
            lo = max(0, int((t - CTX) * SR))
            hi = min(len(B), int((t + CTX) * SR))
            _, q = xcorr_q(B[lo:hi], a)
            if q > thr:
                return t if side == "start" else t + PROBE_REFINE
        return None

    ns = _edge(s - REFINE_WIN, s + REFINE_WIN, "start")
    ne = _edge(e - REFINE_WIN, e + REFINE_WIN, "end")
    return (ns if ns is not None else s, ne if ne is not None else e)


def micro_refine(A, B, s, e, fine_th):
    """Stage 4: sub-0.10 s boundary pass.

    Stage-3 edges are probe-start positions on the 0.25 s grid, offset from
    the true splice boundary by the probe ramp (where a sliding 1 s probe
    just starts to contain matching content, ~half a second early for the
    start edge and late for the end edge). Here q is sampled at STEP_MICRO s
    steps over +/- MICRO_WIN around each edge; a least-squares line fitted
    to the correlation ramp is extrapolated to the local noise floor, and
    that floor crossing (+ probe length for the start edge) is the true
    content boundary. Falls back to linear interpolation of the threshold
    crossing, then to the stage-3 edge, when the ramp is not sampled well
    enough.
    """
    thr = fine_th * math.sqrt(PROBE_MICRO / PROBE_FINE)
    dur = min(len(A), len(B)) / SR
    half = int(round(MICRO_WIN / STEP_MICRO))

    def _q(t):
        i = int(round(t * SR))
        a = A[i:i + PROBE_MICRO * SR]
        if len(a) < PROBE_MICRO * SR:
            return None
        if np.sqrt(np.mean(a ** 2)) < 0.002:      # silent probe -> skip
            return None
        lo = max(0, int((t - CTX) * SR))
        hi = min(len(B), int((t + CTX) * SR))
        _, q = xcorr_q(B[lo:hi], a)
        return q

    def _edge(t_edge, side):
        ts = [min(max(t_edge + (k - half) * STEP_MICRO, 0.0),
                  dur - PROBE_MICRO)
              for k in range(2 * half + 1)]
        qs = [_q(t) for t in ts]
        idx = list(range(2 * half + 1))
        if side == "end":
            idx = idx[::-1]
        above = next((k for k in idx
                      if qs[k] is not None and qs[k] > thr), None)
        below = None
        for k in idx:
            if k == above:
                break
            if qs[k] is not None:
                below = k
        if above is None or below is None:
            return t_edge          # no crossing in window: keep stage-3 edge
        dt = ts[above] - ts[below]
        t_cross = ts[below] + dt * (thr - qs[below]) / (qs[above] - qs[below])
        # least-squares fit of the ramp (the window is narrower than the
        # probe, so every valid sample lies on the ramp) extrapolated to the
        # local noise floor
        t_est = None
        pts = [(ts[k], qs[k]) for k in range(2 * half + 1) if qs[k] is not None]
        if len(pts) >= 4:
            tt = np.array([p[0] for p in pts])
            qq = np.array([p[1] for p in pts])
            m, c = np.polyfit(tt, qq, 1)
            if abs(m) > 1e-4:
                t_base = (min(qq) - c) / m
                if abs(t_base - t_edge) <= 1.25:
                    t_est = t_base + (PROBE_MICRO if side == "start" else 0.0)
        return round(t_est if t_est is not None else t_cross, 3)

    s_ = _edge(s, "start")
    e_ = _edge(e - PROBE_REFINE, "end")      # stage-3 end edge is a probe end
    if not s_ < e_:
        return s, e
    return s_, e_


def refine_boundaries_ncc(A, B, s, e, thr):
    """NCC version of refine_boundaries: same 0.25 s grid search over
    +/- REFINE_WIN around each edge, but scored with xcorr_ncc at threshold
    `thr` (NCC is probe-length independent, so no sqrt rescaling)."""
    dur = min(len(A), len(B)) / SR

    def _edge(t0, t1, side):
        t0 = max(0.0, t0)
        t1 = min(dur - PROBE_REFINE, t1)
        if t1 < t0:
            return None
        n = int(round((t1 - t0) / STEP_REFINE))
        ks = range(n, -1, -1) if side == "end" else range(n + 1)
        for k in ks:
            t = t0 + k * STEP_REFINE
            i = int(round(t * SR))
            a = A[i:i + PROBE_REFINE * SR]
            if len(a) < PROBE_REFINE * SR:
                continue
            if np.sqrt(np.mean(a ** 2)) < NCC_RMS_MIN:
                continue
            lo = max(0, int((t - CTX) * SR))
            hi = min(len(B), int((t + CTX) * SR))
            _, ncc = xcorr_ncc(B[lo:hi], a)
            if ncc > thr:
                return t if side == "start" else t + PROBE_REFINE
        return None

    ns = _edge(s - REFINE_WIN, s + REFINE_WIN, "start")
    ne = _edge(e - REFINE_WIN, e + REFINE_WIN, "end")
    return (ns if ns is not None else s, ne if ne is not None else e)


def micro_refine_ncc(A, B, s, e, thr):
    """NCC version of micro_refine: same 0.10 s grid ramp sampling and
    least-squares floor extrapolation, scored with xcorr_ncc."""
    dur = min(len(A), len(B)) / SR
    half = int(round(MICRO_WIN / STEP_MICRO))

    def _q(t):
        i = int(round(t * SR))
        a = A[i:i + PROBE_MICRO * SR]
        if len(a) < PROBE_MICRO * SR:
            return None
        if np.sqrt(np.mean(a ** 2)) < NCC_RMS_MIN:
            return None
        lo = max(0, int((t - CTX) * SR))
        hi = min(len(B), int((t + CTX) * SR))
        _, ncc = xcorr_ncc(B[lo:hi], a)
        return ncc

    def _edge(t_edge, side):
        ts = [min(max(t_edge + (k - half) * STEP_MICRO, 0.0),
                  dur - PROBE_MICRO)
              for k in range(2 * half + 1)]
        qs = [_q(t) for t in ts]
        idx = list(range(2 * half + 1))
        if side == "end":
            idx = idx[::-1]
        above = next((k for k in idx
                      if qs[k] is not None and qs[k] > thr), None)
        below = None
        for k in idx:
            if k == above:
                break
            if qs[k] is not None:
                below = k
        if above is None or below is None:
            return t_edge
        dt = ts[above] - ts[below]
        t_cross = ts[below] + dt * (thr - qs[below]) / (qs[above] - qs[below])
        t_est = None
        pts = [(ts[k], qs[k]) for k in range(2 * half + 1) if qs[k] is not None]
        if len(pts) >= 4:
            tt = np.array([p[0] for p in pts])
            qq = np.array([p[1] for p in pts])
            m, c = np.polyfit(tt, qq, 1)
            if abs(m) > 1e-4:
                t_base = (min(qq) - c) / m
                if abs(t_base - t_edge) <= 1.25:
                    t_est = t_base + (PROBE_MICRO if side == "start" else 0.0)
        return round(t_est if t_est is not None else t_cross, 3)

    s_ = _edge(s, "start")
    e_ = _edge(e - PROBE_REFINE, "end")
    if not s_ < e_:
        return s, e
    return s_, e_


# --------------------------------------------------------------------------
# whisper confirmation (optional)
# --------------------------------------------------------------------------
def whisper_config():
    config = {"repo": "base", "revision": None}
    path = os.path.join(_SCRIPT_DIR, "whisper-model.json")
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
        config["repo"] = data.get("repo", config["repo"])
        config["revision"] = data.get("resolved_revision") or data.get("revision")
    except (OSError, ValueError, TypeError):
        pass
    return config


def get_whisper(models_dir=None):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None
    # Prefer the bundled models dir next to the script if it exists.
    if models_dir is None:
        local = os.path.join(_SCRIPT_DIR, "models")
        models_dir = local if os.path.isdir(local) else None
    config = whisper_config()
    try:
        return WhisperModel(config["repo"], device="cpu", compute_type="int8",
                            download_root=models_dir,
                            revision=config["revision"])
    except Exception as e:
        print(f"  (whisper unavailable: {e})", flush=True)
        return None


def whisper_check(model, A, s, e):
    """Return (status, note): 'confirmed-japanese' or 'needs-review'."""
    tmid = int((s + e) // 2)
    win = A[int((tmid - 5) * SR):int((tmid + 5) * SR)]
    lang, prob, _ = model.detect_language(audio=win, language_detection_segments=1)
    if lang != "ja" or prob < 0.5:
        return "needs-review", f"language={lang}({prob:.2f}) at {fmt(tmid)}"
    # speech check: music-only regions transcribe to (nearly) nothing
    segs, _ = model.transcribe(win, vad_filter=False, condition_on_previous_text=False)
    text = " ".join(x.text.strip() for x in segs)
    if len(text.replace(" ", "")) < 3:
        return "needs-review", f"no speech transcribed at {fmt(tmid)} (music?)"
    return "confirmed-japanese", f"ja({prob:.2f}) at {fmt(tmid)}"


def _lang_vote(model, x, windows=((0, 30), (120, 150), (600, 630))):
    """Majority language of a stream over several 30 s windows (weighted by
    detection probability). The opening is often the original Japanese on
    BOTH tracks, so a single first-window check is not enough. Returns
    (lang, total_probability); ("??", 0.0) when no window fits the stream.
    """
    votes = {}
    for lo, hi in windows:
        seg = x[int(lo * SR):int(hi * SR)]
        if len(seg) < SR:
            continue
        lang, prob, _ = model.detect_language(audio=seg,
                                              language_detection_segments=1)
        votes[lang] = votes.get(lang, 0.0) + prob
    if not votes:
        return "??", 0.0
    return max(votes.items(), key=lambda kv: kv[1])[0], float(sum(votes.values()))


def auto_check_roles(model, A, B):
    """Verify a:0 is the French dub and a:1 the Japanese original.
    Returns (ok, note)."""
    la, pa = _lang_vote(model, A)
    lb, pb = _lang_vote(model, B)
    note = (f"a:0={la}({pa:.2f}) a:1={lb}({pb:.2f}) "
            f"(windows 0s/2min/10min)")
    if la == "ja" and lb == "fr":
        return False, note + "  -> streams swapped vs assumption"
    return True, note


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
class VideoError(Exception):
    """Per-video failure (bad file, too few streams, ...). In folder mode
    the run continues with the next video."""


VIDEO_EXTS = ("mkv", "mp4", "avi", "mov", "webm", "m4v", "mpg", "mpeg",
              "ts", "m2ts", "wmv", "flv", "ogv", "3gp")


def find_videos(root):
    """All videos under root (recursively, case-insensitive), sorted by path."""
    vids = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            low = fn.lower()
            if any(low.endswith("." + ext) for ext in VIDEO_EXTS):
                vids.append(os.path.join(dirpath, fn))
    return sorted(vids)


def process_video(video, args, model):
    """Run the full detection on one video and write its .cuts.json.
    Raises VideoError on per-video problems (ffprobe/ffmpeg failures,
    wrong stream count, ...)."""
    target, ref = args.target, args.ref

    try:
        streams, vdur = ffprobe_streams(video)
    except (subprocess.CalledProcessError, OSError) as e:
        raise VideoError(f"ffprobe failed: {e}")
    if len(streams) < 2:
        raise VideoError(f"need 2 audio streams, found {len(streams)}")
    if target >= len(streams) or ref >= len(streams):
        raise VideoError(f"stream index out of range ({len(streams)} audio streams)")
    if vdur <= 0:
        raise VideoError("could not determine video duration")

    out_path = args.out or os.path.splitext(video)[0] + ".cuts.json"

    print(f"video      : {video}")
    print(f"duration   : {fmt(vdur)}  ({vdur:.2f}s)")
    print(f"streams    : {len(streams)} audio (target a:{target}, ref a:{ref})")

    tmp = tempfile.mkdtemp(prefix="cutscan_")
    try:
        print("extracting streams ...", flush=True)
        t0 = time.time()
        try:
            wav_t = extract_wav(video, target, tmp)
            wav_r = extract_wav(video, ref, tmp)
        except subprocess.CalledProcessError as e:
            raise VideoError(f"ffmpeg extraction failed: {e}")
        A = load_wav(wav_t)
        B = load_wav(wav_r)
        print(f"  done in {time.time() - t0:.0f}s "
              f"({len(A) / SR:.1f}s / {len(B) / SR:.1f}s)", flush=True)

        roles_note = "assumed (a:0=fr, a:1=ja)"
        if model is not None:
            ok, roles_note = auto_check_roles(model, A, B)
            print(f"roles check: {roles_note}", flush=True)
            if not ok:
                A, B = B, A
                target, ref = ref, target
                print("  -> swapped target/reference", flush=True)

        print(f"coarse scan (probe {PROBE_COARSE}s, stride {STRIDE_COARSE}s, "
              f"q>{args.coarse_th}) ...", flush=True)
        hits = coarse_scan(A, B, args.coarse_th)
        coarse_regions = merge_hits(hits)
        print(f"coarse regions: {coarse_regions}", flush=True)

        # secondary coarse pass with the short probe: splices shorter than
        # the coarse probe are never fully contained by it, so their
        # correlation stays below args.coarse_th and the long probe misses
        # them (e.g. a 7 s splice peaks around q 0.14 on an 8 s probe)
        print(f"coarse scan 2 (probe {PROBE_COARSE2}s, stride {STRIDE_COARSE}s, "
              f"q>{THR_COARSE2}) ...", flush=True)
        hits2 = coarse_scan(A, B, THR_COARSE2, probe=PROBE_COARSE2,
                            stride=STRIDE_COARSE)
        coarse_regions = merge_regions(
            coarse_regions + merge_hits(hits2, gap=6, span=PROBE_COARSE2))

        # tertiary pass with the 1 s probe: fragmentary splices (same scene,
        # different edit/version) match the reference in ~1 s fragments only,
        # so no longer probe ever aligns and passes 1-2 miss them
        print(f"coarse scan 3 (probe {PROBE_COARSE3}s, stride {STRIDE_COARSE3}s, "
              f"q>{THR_COARSE3}) ...", flush=True)
        hits3 = coarse_scan(A, B, THR_COARSE3, probe=PROBE_COARSE3,
                            stride=STRIDE_COARSE3)
        coarse_regions = merge_regions(
            coarse_regions + merge_hits(hits3, gap=6, span=PROBE_COARSE3))
        print(f"coarse regions: {coarse_regions}", flush=True)

        censored, review = [], []
        for i, (s, e) in enumerate(coarse_regions):
            print(f"fine scan region {i + 1}/{len(coarse_regions)} "
                  f"{fmt(s)}-{fmt(e)} ...", flush=True)
            # fine scan: proper NCC first (sees quiet splice tails that q
            # misses); fall back to the q-based scan when NCC finds nothing
            # (e.g. splices from a different recording)
            res = fine_scan_ncc(A, B, s, e, args.ncc_th)
            ncc_path = res is not None
            if not ncc_path:
                res = fine_scan(A, B, s, e, args.fine_th)
                if res is None:
                    # fragmentary splice (same scene, different edit): the 4 s
                    # probe never aligns; retry with the 1 s probe
                    res = fine_scan(A, B, s, e, THR_COARSE3, probe=PROBE_COARSE3)
            if res is None:
                print("  -> no fine match, discarded", flush=True)
                continue
            fs, fe = res
            r0, r1 = fs, fe
            if ncc_path:
                fs, fe = refine_boundaries_ncc(A, B, fs, fe, args.ncc_th)
                fs, fe = micro_refine_ncc(A, B, fs, fe, args.ncc_th)
            else:
                fs, fe = refine_boundaries(A, B, fs, fe, args.fine_th)
                fs, fe = micro_refine(A, B, fs, fe, args.fine_th)
            if (fs, fe) != (r0, r1):
                print(f"  refined edges: {fmt(r0)}-{fmt(r1)} -> "
                      f"{fmt(fs)}-{fmt(fe)}", flush=True)
            if fe - fs < MIN_REGION_S:
                print(f"  -> too short ({fe - fs:.1f}s), discarded", flush=True)
                continue
            if model is not None:
                status, note = whisper_check(model, A, fs, fe)
            else:
                status, note = "unverified", "whisper not used (q-scan only)"
            entry = {"start": fs, "stop": fe, "status": status, "note": note}
            # confirmed and unverified are cut candidates; needs-review (music /
            # other language) is kept separate
            (censored if status in ("confirmed-japanese", "unverified")
             else review).append(entry)
            print(f"  -> {fmt(fs)}-{fmt(fe)}  {status}  ({note})", flush=True)

        # apply margin + clamp + merge. "needs-review" regions (uncertain:
        # shared music, other language, ...) stay in "kept" unless
        # --skip-review is given, so by default nothing is cut that is not
        # known to be an undubbed splice.
        all_cuts = []
        for e in censored + (review if args.skip_review else []):
            s = max(0.0, e["start"] - args.margin)
            e_ = min(vdur, e["stop"] + args.margin)
            if e_ - s > 0.5:
                all_cuts.append((s, e_))
        all_cuts.sort()
        merged = []
        for s, e_ in all_cuts:
            if merged and s <= merged[-1][1] + 0.5:
                merged[-1][1] = max(merged[-1][1], e_)
            else:
                merged.append([s, e_])

        kept = []
        cur = 0.0
        for s, e_ in merged:
            if s - cur > 0.5:
                kept.append({"start": cur, "stop": s})
            cur = max(cur, e_)
        if vdur - cur > 0.5:
            kept.append({"start": cur, "stop": vdur})

        # map final merged cuts back to entries (confirmed vs review)
        censored_out, review_out = [], []
        for s, e_ in merged:
            for e in censored:
                if e["start"] >= s - 1 and e["stop"] <= e_ + 1:
                    censored_out.append({"start": s, "stop": e_,
                                         "status": e["status"],
                                         "note": e["note"]})
                    break
            else:
                for e in review:
                    if e["start"] >= s - 1 and e["stop"] <= e_ + 1:
                        review_out.append({"start": s, "stop": e_,
                                           "status": "needs-review",
                                           "note": e["note"]})
                        break
        if not args.skip_review:
            # review regions were not cut (they stay in "kept"); record them
            # anyway, margin-expanded, so they show up in the JSON and
            # json2xspf.py --review can use them
            for e in review:
                s = max(0.0, e["start"] - args.margin)
                e_ = min(vdur, e["stop"] + args.margin)
                if e_ - s > 0.5:
                    review_out.append({"start": s, "stop": e_,
                                       "status": "needs-review",
                                       "note": e["note"]})
        review_out.sort(key=lambda r: r["start"])
        mr = []
        for r in review_out:
            if mr and r["start"] <= mr[-1]["stop"] + 0.5:
                mr[-1]["stop"] = max(mr[-1]["stop"], r["stop"])
            else:
                mr.append(dict(r))
        review_out = mr

        result = {
            "video": video,
            "generated": datetime.now().isoformat(timespec="seconds"),
            "video_duration_s": round(vdur, 3),
            "target_stream": f"a:{target}",
            "reference_stream": f"a:{ref}",
            "stream_roles": roles_note,
            "method": (f"cross-correlation vs reference track: coarse probe "
                       f"{PROBE_COARSE}s q>{args.coarse_th}, coarse probe "
                       f"{PROBE_COARSE2}s q>{THR_COARSE2}, coarse probe "
                       f"{PROBE_COARSE3}s q>{THR_COARSE3} "
                       f"(short/fragmentary splices), fine/refine/micro: "
                       f"{PROBE_REFINE}s probe NCC>{args.ncc_th} "
                       f"(q fallback: fine probe {PROBE_FINE}s q>{args.fine_th}), "
                       f"refine step {STEP_REFINE}s, micro step {STEP_MICRO}s "
                       f"(ramp extrapolation), margin {args.margin}s"),
            "skip_review": bool(args.skip_review),
            "censored": censored_out,
            "needs_review": review_out,
            "kept": kept,
        }
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        print(f"\ncensored (confirmed): {len(censored_out)}")
        for c in censored_out:
            print(f"  CUT {fmt(c['start'])} -> {fmt(c['stop'])}  ({c['stop'] - c['start']:.1f}s)  [{c['note']}]")
        print(f"needs review       : {len(review_out)}  "
              f"[{'also skipped from kept' if args.skip_review else 'kept in kept (not cut)'}]")
        for c in review_out:
            print(f"  ?   {fmt(c['start'])} -> {fmt(c['stop'])}  ({c['stop'] - c['start']:.1f}s)  [{c['note']}]")
        print(f"kept segments      : {len(kept)}")
        for k in kept:
            print(f"  KEEP {fmt(k['start'])} -> {fmt(k['stop'])}")
        print(f"\nJSON written: {out_path}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video",
                    help="video file, or a folder (all videos in it, "
                         "recursively; existing .cuts.json are skipped)")
    ap.add_argument("--target", type=int, default=0, help="target audio stream index (default 0)")
    ap.add_argument("--ref", type=int, default=1, help="reference audio stream index (default 1)")
    ap.add_argument("--margin", type=float, default=0.5, help="extra seconds around each cut")
    ap.add_argument("--out", default=None, help="JSON output path (single video only)")
    ap.add_argument("--no-whisper", action="store_true")
    ap.add_argument("--models-dir", default=None)
    ap.add_argument("--coarse-th", type=float, default=0.20)
    ap.add_argument("--fine-th", type=float, default=0.15)
    ap.add_argument("--ncc-th", type=float, default=THR_NCC,
                    help="NCC threshold of the fine/refine/micro stages "
                         f"(default {THR_NCC})")
    ap.add_argument("--skip-review", action="store_true",
                    help="also skip 'needs-review' regions from 'kept' "
                         "(default: they stay in 'kept' and are not cut)")
    ap.add_argument("--force", action="store_true",
                    help="folder mode: reprocess videos that already have a .cuts.json")
    args = ap.parse_args()

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        sys.exit("error: ffmpeg/ffprobe not found in PATH")

    skipped = []
    if os.path.isdir(args.video):
        if args.out:
            sys.exit("error: --out cannot be used with a folder")
        videos = find_videos(args.video)
        if not videos:
            sys.exit(f"error: no videos found in {args.video}")
        if not args.force:
            skipped = [v for v in videos
                       if os.path.exists(os.path.splitext(v)[0] + ".cuts.json")]
            for v in skipped:
                print(f"skip (has .cuts.json): {v}", flush=True)
            videos = [v for v in videos if v not in skipped]
            if not videos:
                print(f"{len(skipped)} video(s) already have a .cuts.json "
                      f"(use --force to reprocess)")
                return
        print(f"folder {os.path.abspath(args.video)}: "
              f"{len(videos)} video(s) to process", flush=True)
    elif os.path.isfile(args.video):
        videos = [os.path.abspath(args.video)]
    else:
        sys.exit(f"error: no such file: {args.video}")

    model = None if args.no_whisper else get_whisper(args.models_dir)

    failed = []
    for i, video in enumerate(videos, 1):
        print(f"\n===== [{i}/{len(videos)}] {video} =====", flush=True)
        try:
            process_video(video, args, model)
        except VideoError as e:
            print(f"ERROR: {e}", flush=True)
            failed.append((video, str(e)))
        except Exception as e:
            print(f"ERROR (unexpected): {type(e).__name__}: {e}", flush=True)
            failed.append((video, f"{type(e).__name__}: {e}"))

    print(f"\nDone: {len(videos) - len(failed)}/{len(videos)} processed"
          + (f", {len(skipped)} skipped (existing .cuts.json)" if skipped else ""))
    for v, msg in failed:
        print(f"  FAILED: {v}  ({msg})")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
