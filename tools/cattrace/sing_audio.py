"""The video's sound as a sung score: `work/sing/score.json`, and the page's audio `work/cat-audio.m4a`.

1. The sound track as it is (AAC, copied, not re-encoded): `work/cat-audio.m4a`.
2. The voice apart from the beat: Demucs (htdemucs, `work/sing/sep/vocals.wav`).
3. On the voice, every 10 ms: pitch (Praat's autocorrelation), loudness (RMS dB) and how much of
   the energy is above 3.5 kHz (a fricative's hiss).
4. Syllables: voiced runs over a loudness floor, split at loudness dips (a consonant inside the
   run) and where the pitch steps and stays (a new note on the same vowel). Notes over 10 dB
   under the loudest are dropped: the faint backing voice under the keys at the end.
5. Phones: wav2vec2 trained on IPA (facebook/wav2vec2-xlsr-53-espeak-cv-ft, any language), each with
   its time. Each syllable takes the vowel heard in it and the consonants heard at the boundary
   before it (after a rest, the ones just after the last note close that note instead). A
   boundary where the voice stops or dips but no consonant was heard gets one by its sound: /s/
   if it hisses, /t/ for a silence, /n/ for a voiced dip.
The score holds the syllables (time, length, MIDI pitch, onset/nucleus/coda in IPA, phrase ends)
and the 10 ms frames. It stays out of the checkout: it is what was heard.
"""
import json
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import parselmouth
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from common import VIDEO, WORK, load_json, save_json

SING = WORK / "sing"
AUDIO = WORK / "cat-audio.m4a"
VOCALS = SING / "sep" / "vocals.wav"
PHONES = SING / "phones.json"
OUT = SING / "score.json"
PHONE_MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
CACHE = Path.home() / ".cache" / "chimera-cat" / "hf"
HOP = 0.01
# a frame is sung when it has a pitch and is within this of the loudest
FLOOR_DB = -26
# a note whose loudest moment is under this is the faint backing voice of the last seconds: the throat rests
NOTE_DB = -10
# a dip this deep inside a voiced run is a consonant
DIP_DB = 4
# a boundary hisses when this much of its energy (dB) is above 3.5 kHz
HISS_DB = -8
# a gap longer than this between notes is a rest (the phrase ends)
REST = 0.25
VOWELS = set("aeiouyæøœɐɑɒɔəɛɜɝɤɨɪɯʊʌ")
# phones the engine lacks, or that read better as their English neighbour in a song
SWAP = {"ɜ": "ə", "q": "k", "r": "ɹ", "ɾ": "ɹ", "ɡ": "g"}


def separate():
    if VOCALS.exists():
        return
    st = SING / "audio44st.wav"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(VIDEO), "-vn", "-ac", "2", "-ar", "44100", str(st)], check=True)
    subprocess.run([sys.executable, "-m", "demucs", "-o", str(SING / "sep"), "-d", "cpu", str(st)], check=True)
    for f in (SING / "sep" / "htdemucs" / st.stem).glob("*.wav"):
        f.rename(SING / "sep" / f.name)


def frames(y, sr):
    p = parselmouth.Sound(y.astype(np.float64), sr).to_pitch_ac(time_step=HOP, pitch_floor=120, pitch_ceiling=1100, voicing_threshold=0.5)
    hop = int(sr * HOP)
    r = librosa.feature.rms(y=y, frame_length=int(sr * 0.03), hop_length=hop, center=True)[0]
    t = np.arange(len(r)) * HOP
    f0 = np.interp(t, p.xs(), p.selected_array["frequency"], left=0, right=0)
    db = 20 * np.log10(r + 1e-5)
    db -= db.max()
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop)) ** 2
    hi = librosa.fft_frequencies(sr=sr, n_fft=1024) > 3500
    hiss = 10 * np.log10(S[hi].sum(0) + 1e-9) - 10 * np.log10(S.sum(0) + 1e-9)
    return t, f0, db, np.pad(hiss, (0, max(0, len(t) - len(hiss))), mode="edge")[: len(t)]


def unjump(midi, voiced):
    """Octave errors: a frame an octave off the run's local median is folded back."""
    m = midi.copy()
    idx = np.flatnonzero(voiced)
    for k in idx:
        near = midi[idx[(idx >= k - 10) & (idx <= k + 10)]]
        d = m[k] - np.median(near)
        if abs(d) > 7:
            m[k] -= 12 * np.round(d / 12)
    return m


def merge_short(pieces, least=0.08):
    """A piece shorter than `least` joins the neighbour nearer in pitch (keeping the first one's boundary)."""
    while len(pieces) > 1:
        k = min(range(len(pieces)), key=lambda i: pieces[i]["t1"] - pieces[i]["t0"])
        p = pieces[k]
        if p["t1"] - p["t0"] >= least:
            break
        cands = [i for i in (k - 1, k + 1) if 0 <= i < len(pieces)]
        j = min(cands, key=lambda i: abs(pieces[i]["midi"] - p["midi"]))
        a, b = sorted((j, k))
        w0, w1 = pieces[a]["t1"] - pieces[a]["t0"], pieces[b]["t1"] - pieces[b]["t0"]
        pieces[a:b + 1] = [{**pieces[a], "t1": pieces[b]["t1"], "midi": round((pieces[a]["midi"] * w0 + pieces[b]["midi"] * w1) / (w0 + w1), 2), "peak": max(pieces[a]["peak"], pieces[b]["peak"])}]
    return pieces


def notes_from(t, f0, db, hiss):
    voiced = (f0 > 0) & (db > FLOOR_DB)
    midi = unjump(np.where(f0 > 0, librosa.hz_to_midi(np.maximum(f0, 1)), 0), voiced)
    dips = set(find_peaks(-gaussian_filter1d(db, 2), prominence=DIP_DB, distance=6)[0].tolist())
    out, i, last = [], 0, None
    while i < len(t):
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < len(t) and voiced[j]:
            j += 1
        if j - i >= 6:
            m = np.array([np.median(midi[max(i, k - 3):min(j, k + 4)]) for k in range(i, j)])
            cuts = {k: "dip" for k in dips if i + 6 <= k <= j - 6}
            # where the pitch steps by over 1.5 semitones and holds for 50 ms each side
            for k in range(i + 5, j - 5):
                if abs(m[k + 5 - i] - m[k - 5 - i]) > 1.5 and abs(np.median(m[k - i:k + 5 - i]) - np.median(m[max(0, k - 5 - i):k - i])) > 1.2:
                    if all(abs(k - c) >= 8 for c in cuts):
                        cuts[k] = "pitch"
            edges = [i, *sorted(cuts), j]
            gap = hiss[last:i].max() if last is not None and i > last else -99
            pieces = []
            for a, b in zip(edges, edges[1:]):
                if a == i:
                    before = {"kind": "gap" if last is not None else "start", "len": round((i - last) * HOP, 3) if last is not None else 0, "hiss": bool(gap > HISS_DB)}
                else:
                    before = {"kind": cuts[a], "len": 0, "hiss": bool(hiss[a] > HISS_DB)}
                pieces.append({"t0": round(float(t[a]), 3), "t1": round(float(t[b - 1]) + HOP, 3), "midi": round(float(np.median(midi[a:b])), 2), "peak": round(float(db[a:b].max()), 1), "before": before})
            out.extend(p for p in merge_short(pieces) if p["peak"] >= NOTE_DB)
            last = j
        i = j
    return out


def phones(y, sr):
    if PHONES.exists():
        return load_json(PHONES)
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    fe = Wav2Vec2FeatureExtractor.from_pretrained(PHONE_MODEL, cache_dir=str(CACHE))
    model = Wav2Vec2ForCTC.from_pretrained(PHONE_MODEL, cache_dir=str(CACHE)).eval()
    vocab = {i: k for k, i in json.load(open(hf_hub_download(PHONE_MODEL, "vocab.json", cache_dir=str(CACHE)))).items()}
    x = librosa.resample(y, orig_sr=sr, target_sr=16000)
    with torch.no_grad():
        logits = model(torch.tensor(fe(x, sampling_rate=16000, return_tensors="pt").input_values[0])[None]).logits[0]
    ids = logits.argmax(-1).numpy()
    fps = len(ids) / (len(x) / 16000)
    out, prev = [], -1
    for i, k in enumerate(ids):
        if k != prev and vocab[k] not in ("<pad>", "<s>", "</s>", "<unk>", "|"):
            ph = vocab[k].replace("ː", "")
            out.append({"t": round(i / fps, 3), "ph": SWAP.get(ph, ph)})
        prev = k
    save_json(PHONES, out)
    return out


def is_vowel(ph):
    return ph[0] in VOWELS


def syllables(notes, ph):
    """Each note's onset, nucleus and coda from the phones heard around it."""
    vow = [p for p in ph if is_vowel(p["ph"])]
    for k, n in enumerate(notes):
        inside = [v for v in vow if n["t0"] - 0.06 <= v["t"] < n["t1"]]
        near = inside or sorted(vow, key=lambda v: abs(v["t"] - n["t0"]))[:1]
        n["nucleus"] = near[0]["ph"] if near and abs(near[0]["t"] - n["t0"]) < 0.3 else "ə"
        n["onset"], n["coda"], n["guessed"] = [], [], False
        n["phraseEnd"] = bool(k == len(notes) - 1 or notes[k + 1]["t0"] - n["t1"] > REST)
    for c in (p for p in ph if not is_vowel(p["ph"])):
        # the boundary it was heard at: from the note before's end to this note's vowel
        at = [k for k, n in enumerate(notes) if (notes[k - 1]["t1"] - 0.05 if k else 0) <= c["t"] <= n["t0"] + 0.06]
        if not at:
            continue
        k = at[0]
        prev = notes[k - 1] if k else None
        if prev and prev["phraseEnd"] and c["t"] < prev["t1"] + 0.15:
            prev["coda"].append(c["ph"])
        else:
            notes[k]["onset"].append(c["ph"])
    for k, n in enumerate(notes):
        n["onset"] = [p for i, p in enumerate(n["onset"]) if i == 0 or p != n["onset"][i - 1]][-2:]
        n["coda"] = n["coda"][:2]
        b = n["before"]
        if k and not n["onset"] and not notes[k - 1]["phraseEnd"] and b["kind"] in ("gap", "dip"):
            n["onset"] = ["s" if b["hiss"] else "t" if b["kind"] == "gap" else "n"]
            n["guessed"] = True
    return notes


def main():
    SING.mkdir(parents=True, exist_ok=True)
    if not AUDIO.exists():
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(VIDEO), "-vn", "-c:a", "copy", str(AUDIO)], check=True)
    separate()
    y, sr = librosa.load(str(VOCALS), sr=None, mono=True)
    t, f0, db, hiss = frames(y, sr)
    notes = syllables(notes_from(t, f0, db, hiss), phones(y, sr))
    save_json(OUT, {
        "hop": HOP,
        "duration": round(len(y) / sr, 3),
        "notes": notes,
        "f0": [round(float(v), 1) for v in f0],
        "db": [round(float(v), 1) for v in db],
    })
    for n in notes:
        b = n["before"]
        print(f"{n['t0']:6.2f}-{n['t1']:6.2f} midi {n['midi']:5.1f} {b['kind'][:3]}{'~' if b['hiss'] else ' '} {' '.join(n['onset']):>5}{'*' if n['guessed'] else ' '}[{n['nucleus']}] {' '.join(n['coda']):<5}{' |' if n['phraseEnd'] else ''}")
    print(f"{OUT}: {len(notes)} syllables ({sum(n['guessed'] for n in notes)} with a consonant guessed from the sound); audio {AUDIO} {AUDIO.stat().st_size} bytes")


if __name__ == "__main__":
    main()
