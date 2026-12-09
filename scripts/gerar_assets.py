"""Gera assets/melody.json e assets/demo.wav a partir de uma única definição.

Uso: python scripts/gerar_assets.py

Melodia original e simples (sem direitos de terceiros), 100 BPM, em torno de
C4–A4. O acompanhamento contém: dois cliques de preparação, um acorde suave
por compasso e uma guia melódica discreta. Use fones de ouvido: o
acompanhamento captado pelo microfone pode ser detectado como voz.
A duração do WAV coincide exatamente com `duration_s` do mapa.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

RAIZ = Path(__file__).resolve().parent.parent
TAXA = 16_000
BATIDA_S = 0.6  # 100 BPM

# (nota MIDI, duração em batidas); None = pausa.
FRASES = [
    [(60, 1), (62, 1), (64, 1), (67, 2), (None, 1)],
    [(69, 1), (67, 1), (64, 1), (62, 2), (None, 1)],
    [(64, 1), (65, 1), (67, 1), (64, 2), (None, 1)],
    [(62, 1), (64, 1), (62, 1), (60, 3)],
]
INICIO_BATIDAS = 2  # Dois cliques de preparação antes da primeira nota.
CAUDA_BATIDAS = 1
# Acordes (tríades MIDI) por intervalo de batidas [início, fim).
ACORDES = [
    (0, 5, (48, 52, 55)), (5, 8, (43, 47, 50)),
    (8, 11, (41, 45, 48)), (11, 14, (43, 47, 50)),
    (14, 17, (48, 52, 55)), (17, 20, (45, 48, 52)),
    (20, 23, (43, 47, 50)), (23, 27, (48, 52, 55)),
]


def midi_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def construir_notas() -> tuple[list[dict], float]:
    notas, batida = [], INICIO_BATIDAS
    for frase in FRASES:
        for midi, dur in frase:
            if midi is not None:
                notas.append({"start_s": round(batida * BATIDA_S, 6),
                              "end_s": round((batida + dur) * BATIDA_S, 6),
                              "midi_note": midi})
            batida += dur
    return notas, round((batida + CAUDA_BATIDAS) * BATIDA_S, 6)


def envelope(n: int, ataque: int, liberacao: int) -> np.ndarray:
    env = np.ones(n)
    a, r = min(ataque, n // 2), min(liberacao, n // 2)
    if a:
        env[:a] = np.linspace(0, 1, a)
    if r:
        env[-r:] = np.linspace(1, 0, r)
    return env


def sintetizar(notas: list[dict], duracao_s: float) -> np.ndarray:
    total = int(round(duracao_s * TAXA))
    audio = np.zeros(total)
    t_all = np.arange(total) / TAXA
    # Cliques de preparação e marcação suave de tempo.
    for b in range(int(round(duracao_s / BATIDA_S))):
        i = int(round(b * BATIDA_S * TAXA))
        n = min(int(0.03 * TAXA), total - i)
        amp = 0.25 if b < INICIO_BATIDAS else 0.05
        tt = np.arange(n) / TAXA
        audio[i:i + n] += amp * np.sin(2 * np.pi * 1500 * tt) * np.exp(-tt / 0.006)
    # Acordes suaves (uma oitava abaixo da melodia).
    for ini, fim, triade in ACORDES:
        a, z = int(round(ini * BATIDA_S * TAXA)), min(int(round(fim * BATIDA_S * TAXA)), total)
        tt = t_all[a:z]
        env = envelope(z - a, int(0.08 * TAXA), int(0.15 * TAXA))
        for m in triade:
            f = midi_hz(m)
            audio[a:z] += 0.045 * env * (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt))
    # Guia melódica discreta.
    for nota in notas:
        a, z = int(round(nota["start_s"] * TAXA)), int(round(nota["end_s"] * TAXA))
        tt = t_all[a:z]
        f = midi_hz(nota["midi_note"])
        env = envelope(z - a, int(0.02 * TAXA), int(0.05 * TAXA))
        audio[a:z] += 0.12 * env * (np.sin(2 * np.pi * f * tt) + 0.25 * np.sin(4 * np.pi * f * tt))
    pico = np.max(np.abs(audio))
    if pico > 0.6:
        audio *= 0.6 / pico
    return audio.astype(np.float32)


def main(destino: Path = RAIZ / "assets") -> None:
    notas, duracao = construir_notas()
    melodia = {"schema_version": "0.1", "song_id": "demo-pds-01",
               "title": "Melodia de Demonstração PDS", "duration_s": duracao,
               "tuning_a4_hz": 440.0, "notes": notas}
    destino.mkdir(parents=True, exist_ok=True)
    (destino / "melody.json").write_text(json.dumps(melodia, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    sf.write(destino / "demo.wav", sintetizar(notas, duracao), TAXA, subtype="PCM_16")
    print(f"{len(notas)} notas, {duracao:.2f} s -> {destino}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "assets")
