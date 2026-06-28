"""Synthesize the voiceover line by line and derive the video timeline from it.

Usage: python narrate.py MODEL OUT_DIR [VOICE]
  MODEL is either a Kokoro model directory (holding kokoro-v1.0.onnx and voices-v1.0.bin,
  default voice "af_heart") or a Piper .onnx voice file.
Writes OUT_DIR/voice.wav (48 kHz mono) and OUT_DIR/timeline.json.
Scene boundaries are snapped up to the music's beat grid (0.5 s at 120 BPM).
"""
import json
import math
import os
import subprocess
import sys
import wave

import numpy as np

SR = 48000
BEAT = 0.5
GAP = 0.35        # pause between lines
LEAD = 0.6        # silence at the start of each scene
TAIL = 0.8        # hold after the last line of a scene

# (scene id, [(spoken text, subtitle text)])
SCENES = [
    ("problem", [
        ("Here is the same Bible verse, in English and in Amharic. GPT-4o's tokenizer needs fourteen tokens for the English, and sixty-five for the Amharic.",
         "Here is the same Bible verse, in English and in Amharic. GPT-4o's tokenizer needs 14 tokens for the English, and 65 for the Amharic."),
        ("Tokens are what you pay for, what you wait for, and what fills the context window. So some languages pay a tax.",
         "Tokens are what you pay for, what you wait for, and what fills the context window. So some languages pay a tax."),
    ]),
    ("context", [
        ("We measured one hundred and two languages on four tokenizers. Moving from GPT-4's tokenizer to GPT-4o's cut the median tax from one point nine times to one point five.",
         "We measured 102 languages on four tokenizers. Moving from GPT-4's tokenizer to GPT-4o's cut the median tax from 1.9× to 1.5×."),
        ("But the worst cases barely moved. Ojibwa still pays almost ten times, and twenty-nine percent of languages still pay double.",
         "But the worst cases barely moved. Ojibwa still pays almost 10×, and 29% of languages still pay double."),
    ]),
    ("solution", [
        ("Our idea: don't rebuild the tokenizer. Keep it frozen, and add a small set of merges learned from one language's own text.",
         "Our idea: don't rebuild the tokenizer. Keep it frozen, and add a small set of merges learned from one language's own text."),
        ("We call it Parity. And we wrote down what we expected before running it.",
         "We call it Parity. And we wrote down what we expected before running it."),
    ]),
    ("results", [
        ("With a thousand extra merges, the high-tax languages save forty-seven percent of their tokens on books held out from training. English saves three and a half.",
         "With 1,000 extra merges, the high-tax languages save 47% of their tokens on books held out from training. English saves 3.5%."),
        ("That Amharic verse drops from sixty-five tokens to fifteen. Almost exactly English.",
         "That Amharic verse drops from 65 tokens to 15. Almost exactly English."),
        ("One honest catch: part of what the merges learn is vocabulary from the training text. On a different document, the saving falls from forty-one to thirty-one percent.",
         "One honest catch: part of what the merges learn is vocabulary from the training text. On a different document, the saving falls from 41% to 31%."),
    ]),
    ("outro", [
        ("So spend vocabulary where the tax is, and learn it from your own text.",
         "So spend vocabulary where the tax is, and learn it from your own text."),
        ("Parity. The same words, the same token bill. Paper, code and Colab are open source.",
         "Parity. The same words, the same token bill. Paper, code and Colab are open source."),
    ]),
]


_KOKORO = None


def synth(model, text, path, voice=None):
    global _KOKORO
    if os.path.isdir(model):  # Kokoro (Apache-2.0): natural prosody
        if _KOKORO is None:
            from kokoro_onnx import Kokoro
            _KOKORO = Kokoro(os.path.join(model, "kokoro-v1.0.onnx"), os.path.join(model, "voices-v1.0.bin"))
        x, sr = _KOKORO.create(text, voice=voice or "af_heart", speed=1.0, lang="en-us")
        x = np.asarray(x, dtype=float)
    else:  # Piper
        subprocess.run([sys.executable, "-m", "piper", "-m", model, "-f", path, "--length-scale", "1.02"],
                       input=text.encode(), check=True, capture_output=True)
        with wave.open(path) as w:
            sr, n = w.getframerate(), w.getnframes()
            x = np.frombuffer(w.readframes(n), dtype="<i2").astype(float) / 32768
    # resample to 48 kHz (linear interpolation is fine for speech at this ratio)
    t_new = np.arange(int(len(x) * SR / sr)) / SR
    y = np.interp(t_new, np.arange(len(x)) / sr, x)
    # trim leading/trailing silence
    idx = np.flatnonzero(np.abs(y) > 0.01)
    return y[max(0, idx[0] - 480): idx[-1] + 2400] if len(idx) else y


def main():
    model, out = sys.argv[1], sys.argv[2]
    voice = sys.argv[3] if len(sys.argv) > 3 else None
    pieces, scenes, subs = [], [], []
    t = 0.0
    for sid, lines in SCENES:
        start = t
        t += LEAD
        cues = []
        for k, (spoken, shown) in enumerate(lines):
            y = synth(model, spoken, f"{out}/line-{sid}-{k}.wav", voice)
            cues.append(round(t, 3))
            pieces.append((t, y))
            subs.append({"t0": round(t, 3), "t1": round(t + len(y) / SR, 3), "text": shown})
            t += len(y) / SR + GAP
        t += TAIL - GAP
        end = math.ceil(t / BEAT) * BEAT
        scenes.append({"id": sid, "start": start, "end": end, "cues": cues})
        t = end
    total = t + 0.5
    voice = np.zeros(int(total * SR))
    for t0, y in pieces:
        i = int(t0 * SR)
        voice[i:i + len(y)] += y
    voice /= max(1e-9, np.abs(voice).max()) / 0.9
    with wave.open(f"{out}/voice.wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((voice * 32767).astype("<i2").tobytes())
    json.dump({"duration": total, "scenes": scenes, "subs": subs}, open(f"{out}/timeline.json", "w"), indent=1)
    print(f"voice: {total:.1f} s, scenes: " + ", ".join(f"{s['id']} {s['start']:.1f}-{s['end']:.1f}" for s in scenes))


if __name__ == "__main__":
    main()
