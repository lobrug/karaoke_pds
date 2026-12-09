"""Importador de `.mid`/`.kar` com letras sincronizadas e síntese de acompanhamento.

Lê Standard MIDI Files (SMF formato 0/1) em Python puro, sem dependências
externas além de NumPy e SoundFile:
- mapa de tempo variável (`Set Tempo 0x51`);
- letras embutidas (`Lyric 0x05` / `Text 0x01`, incluindo formato Soft Karaoke
  `@KMIDI` com `\\` e `/`) ou arquivo `.lrc` paralelo opcional;
- seleção automática da trilha vocal por alinhamento com os timestamps das letras;
- conversão monofônica para avaliação musical (notas contíguas da mesma classe
  de altura são unidas em uma sustentação, preservando as sílabas em `lyrics`);
- síntese vetorial de acompanhamento (ou uso de `.wav` externo homônimo).
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
import struct

import numpy as np
import soundfile as sf

from src.audio_capture import _preparar_pcm, carregar_wav
from src.contracts import LyricPhrase, LyricToken, Melody, ReferenceNote
from src.music import estimar_tom_histograma, estimar_tom_melodia, transpor_melodia


EPS_CONTIGUO_S = 0.030
DURACAO_MIN_NOTA_S = 0.025


@dataclass(frozen=True)
class SongEntry:
    """Item do catálogo de músicas disponível para a interface/runtime."""

    song_id: str
    title: str
    path: Path
    kind: str  # "json" | "midi"
    wav_path: Path | None = None
    cover_path: Path | None = None
    original_key: tuple[int, bool] | None = None


@dataclass(frozen=True)
class _MidiNote:
    start_tick: int
    end_tick: int
    channel: int
    pitch: int
    velocity: int
    program: int


@dataclass(frozen=True)
class _MidiTrack:
    index: int
    name: str
    notes: tuple[_MidiNote, ...]
    lyrics: tuple[tuple[int, str], ...]
    texts: tuple[tuple[int, str], ...]


# --------------------------------------------------------------------------
# Parser SMF (Standard MIDI File)
# --------------------------------------------------------------------------

def _read_vlq(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    while True:
        b = buf[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            return val, pos


def _decodificar_texto(dados: bytes) -> str:
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return dados.decode(enc)
        except UnicodeDecodeError:
            continue
    return dados.decode("latin-1", errors="replace")


def _ler_smf(caminho: Path) -> tuple[int, list[tuple[int, int]], list[_MidiTrack]]:
    data = caminho.read_bytes()
    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError(f"Arquivo MIDI inválido: {caminho}")
    hdr_len, fmt, ntracks, division = struct.unpack(">IHHH", data[4:14])
    if division & 0x8000:
        raise ValueError("Divisão SMPTE não suportada.")
    ppqn = division
    pos = 8 + hdr_len
    tempos: list[tuple[int, int]] = [(0, 500_000)]
    tracks: list[_MidiTrack] = []

    for ti in range(ntracks):
        if pos + 8 > len(data) or data[pos:pos + 4] != b"MTrk":
            break
        tlen = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        tbuf = data[pos + 8:pos + 8 + tlen]
        pos += 8 + tlen

        p, tick, running = 0, 0, 0
        tname = ""
        progs = {c: 0 for c in range(16)}
        ativos: dict[tuple[int, int], tuple[int, int, int]] = {}
        notas: list[_MidiNote] = []
        lyrics: list[tuple[int, str]] = []
        texts: list[tuple[int, str]] = []

        while p < len(tbuf):
            dt, p = _read_vlq(tbuf, p)
            tick += dt
            if p >= len(tbuf):
                break
            b = tbuf[p]
            if b == 0xFF:
                if p + 2 > len(tbuf):
                    break
                mtype = tbuf[p + 1]
                mlen, p = _read_vlq(tbuf, p + 2)
                mdata = tbuf[p:p + mlen]
                p += mlen
                if mtype == 0x2F:
                    break
                if mtype == 0x51 and len(mdata) == 3:
                    us = (mdata[0] << 16) | (mdata[1] << 8) | mdata[2]
                    if us > 0:
                        tempos.append((tick, us))
                elif mtype == 0x03:
                    tname = _decodificar_texto(mdata).strip()
                elif mtype == 0x05:
                    lyrics.append((tick, _decodificar_texto(mdata)))
                elif mtype == 0x01:
                    texts.append((tick, _decodificar_texto(mdata)))
            elif b in (0xF0, 0xF7):
                slen, p = _read_vlq(tbuf, p + 1)
                p += slen
            else:
                if b & 0x80:
                    running = b
                    p += 1
                ev, ch = running & 0xF0, running & 0x0F
                if ev in (0xC0, 0xD0):
                    if p >= len(tbuf):
                        break
                    val = tbuf[p]
                    p += 1
                    if ev == 0xC0:
                        progs[ch] = val
                elif ev in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
                    if p + 1 >= len(tbuf):
                        break
                    d1, d2 = tbuf[p], tbuf[p + 1]
                    p += 2
                    if ev == 0x90 and d2 > 0:
                        # Fecha nota anterior de mesma altura caso re-disparada sem Note Off.
                        prev = ativos.pop((ch, d1), None)
                        if prev is not None and tick > prev[0]:
                            notas.append(_MidiNote(prev[0], tick, ch, d1, prev[1], prev[2]))
                        ativos[(ch, d1)] = (tick, d2, progs[ch])
                    elif ev == 0x80 or (ev == 0x90 and d2 == 0):
                        prev = ativos.pop((ch, d1), None)
                        if prev is not None and tick > prev[0]:
                            notas.append(_MidiNote(prev[0], tick, ch, d1, prev[1], prev[2]))
                else:
                    break

        tracks.append(_MidiTrack(ti, tname, tuple(notas), tuple(lyrics), tuple(texts)))

    return ppqn, tempos, tracks


class _MapaTempo:
    """Conversão exata de ticks MIDI para segundos com suporte a BPM variável."""

    def __init__(self, ppqn: int, eventos: list[tuple[int, int]]) -> None:
        eventos_ord = sorted(eventos, key=lambda x: x[0])
        # Mantém o último Set Tempo quando múltiplos ocorrem no mesmo tick.
        limpos: list[tuple[int, int]] = []
        for tk, us in eventos_ord:
            if limpos and limpos[-1][0] == tk:
                limpos[-1] = (tk, us)
            else:
                limpos.append((tk, us))
        self._ticks: list[int] = []
        self._tempos_s: list[float] = []
        self._us: list[int] = []
        self._ppqn = ppqn
        t_acum = 0.0
        tk_ant = 0
        us_ant = limpos[0][1]
        for tk, us in limpos:
            t_acum += (tk - tk_ant) * (us_ant / 1_000_000.0) / ppqn
            self._ticks.append(tk)
            self._tempos_s.append(t_acum)
            self._us.append(us)
            tk_ant, us_ant = tk, us

    def para_segundos(self, tick: int) -> float:
        idx = bisect.bisect_right(self._ticks, tick) - 1
        idx = max(0, idx)
        dt = tick - self._ticks[idx]
        return self._tempos_s[idx] + dt * (self._us[idx] / 1_000_000.0) / self._ppqn


# --------------------------------------------------------------------------
# Letras (Soft Karaoke / Lyrics 0x05 / .lrc) e trilha vocal
# --------------------------------------------------------------------------

def _extrair_titulo_kar(tracks: list[_MidiTrack], fallback: str) -> str:
    titulos: list[str] = []
    for tr in tracks:
        for _, txt in tr.texts:
            if txt.startswith("@T"):
                val = txt[2:].strip()
                if val and not val.lower().startswith(("karaoke", "lyrics", "(", ".kar")):
                    titulos.append(val)
                if len(titulos) == 2:
                    break
        if len(titulos) == 2:
            break
    if len(titulos) >= 2:
        a, b = titulos[0], titulos[1]
        if len(a) <= 45 and len(b) <= 45:
            return f"{b} — {a}"
        return a
    if titulos:
        return titulos[0]
    if tracks and tracks[0].name and ";" in tracks[0].name:
        partes = [p.strip() for p in tracks[0].name.split(";", 1) if p.strip()]
        if len(partes) == 2:
            return f"{partes[1]} — {partes[0]}"
    return fallback


def _coletar_eventos_letra(tracks: list[_MidiTrack]) -> list[tuple[int, str]]:
    """Extrai tokens de letra (prefere Meta 0x05 Lyric; senão 0x01 Text de Words)."""
    ev_05 = [(tk, txt) for tr in tracks for tk, txt in tr.lyrics if not txt.startswith("@")]
    if ev_05:
        return sorted(ev_05, key=lambda x: x[0])

    melhor_tr = max(
        tracks,
        key=lambda tr: sum(1 for _, t in tr.texts if not t.startswith("@") and t.strip()),
        default=None,
    )
    if melhor_tr is None:
        return []
    return sorted(((tk, txt) for tk, txt in melhor_tr.texts if not txt.startswith("@")),
                  key=lambda x: x[0])


def _ler_linhas_lrc(lrc_path: Path) -> list[tuple[float, str]]:
    if not lrc_path.is_file():
        return []
    padrao = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]")
    linhas: list[tuple[float, str]] = []
    for raw in lrc_path.read_text(encoding="utf-8", errors="replace").splitlines():
        matches = list(padrao.finditer(raw))
        if not matches:
            continue
        texto = padrao.sub("", raw).strip()
        if not texto:
            continue
        for m in matches:
            t = int(m.group(1)) * 60.0 + float(m.group(2))
            linhas.append((t, texto))
    linhas.sort(key=lambda x: x[0])
    return linhas


def _carregar_lrc(
    lrc_path: Path,
    notas_ref: tuple[ReferenceNote, ...] = (),
    duracao_s: float | None = None,
    offset_s: float = 0.0,
) -> tuple[LyricPhrase, ...]:
    linhas = _ler_linhas_lrc(lrc_path)
    if not linhas:
        return ()
    inicios_ref = [n.start_s for n in notas_ref]
    frases: list[LyricPhrase] = []
    for i, (t_raw, txt) in enumerate(linhas):
        t = t_raw + offset_s
        prox_t = (linhas[i + 1][0] + offset_s) if i + 1 < len(linhas) else (t + 3.5)
        if duracao_s is not None:
            prox_t = min(prox_t, duracao_s)
        fim = prox_t
        if notas_ref:
            j0 = bisect.bisect_left(inicios_ref, t - 0.12)
            j1 = bisect.bisect_left(inicios_ref, prox_t - 0.08)
            if j1 > j0:
                fim_notas = max(notas_ref[j].end_s for j in range(j0, j1))
                fim = min(prox_t, max(t + 0.25, fim_notas + 0.08))
            else:
                fim = min(prox_t, t + 3.2)
        fim = max(fim, t + 0.2)
        palavras = txt.split()
        if len(palavras) > 1:
            pesos = [max(1, len(p)) for p in palavras]
            soma_p = float(sum(pesos))
            dur_frase = fim - t
            tokens_lista: list[LyricToken] = []
            acum = 0.0
            for k, (pal, peso) in enumerate(zip(palavras, pesos)):
                a = t + dur_frase * (acum / soma_p)
                acum += peso
                b = fim if k == len(palavras) - 1 else t + dur_frase * (acum / soma_p)
                texto_tok = pal if k == 0 else f" {pal}"
                tokens_lista.append(LyricToken(round(a, 6), round(max(a + 0.04, b), 6), texto_tok, phrase_index=i))
            tokens = tuple(tokens_lista)
        else:
            tokens = (LyricToken(round(t, 6), round(fim, 6), txt, phrase_index=i),)
        frases.append(LyricPhrase(i, round(t, 6), round(fim, 6), tokens))
    return tuple(frases)


def _selecionar_canal_vocal(
    ppqn: int,
    tracks: list[_MidiTrack],
    eventos_letra: list[tuple[int, str]],
    *,
    mapa: _MapaTempo | None = None,
    tempos_lrc_s: tuple[float, ...] = (),
) -> tuple[int, int, tuple[_MidiNote, ...]]:
    """Seleciona `(track_index, channel, notas)` da melodia vocal (suporta SMF 0 e 1)."""
    candidatos: list[tuple[int, int, str, tuple[_MidiNote, ...]]] = []
    for tr in tracks:
        if not tr.notes:
            continue
        por_canal: dict[int, list[_MidiNote]] = {}
        for nota in tr.notes:
            if nota.channel != 9:
                por_canal.setdefault(nota.channel, []).append(nota)
        for ch, lista in por_canal.items():
            candidatos.append((tr.index, ch, tr.name, tuple(lista)))
    if not candidatos:
        raise ValueError("Nenhuma trilha melódica encontrada no arquivo MIDI.")

    tol = max(1, ppqn // 6)
    ticks_letra = [tk for tk, txt in eventos_letra if txt.strip("\\/\r\n *")]

    if ticks_letra:
        def pontuacao(item: tuple[int, int, str, tuple[_MidiNote, ...]]) -> tuple[int, int, int, int]:
            _, _, tr_name, notas = item
            starts = sorted(n.start_tick for n in notas)
            hits = 0
            for lt in ticks_letra:
                idx = bisect.bisect_left(starts, lt)
                if any(0 <= j < len(starts) and abs(starts[j] - lt) <= tol for j in (idx - 1, idx)):
                    hits += 1
            nome = tr_name.lower()
            bonus_nome = 1 if any(k in nome for k in ("voc", "voice", "melod", "cant")) else 0
            pitches = [n.pitch for n in notas if n.pitch >= 36]
            med = float(np.median(pitches)) if pitches else 0.0
            faixa_vocal = 1 if 50 <= med <= 78 else 0
            return (hits, bonus_nome, faixa_vocal, -len(notas))

        ti, ch, _, notas = max(candidatos, key=pontuacao)
        return ti, ch, notas

    tol_tick_mono = max(1, ppqn // 16)

    def pontuacao_sem_letra(item: tuple[int, int, str, tuple[_MidiNote, ...]]) -> tuple:
        _, _, tr_name, notas = item
        nome = tr_name.lower()
        bonus_nome = 1 if any(k in nome for k in ("voc", "voice", "melod", "cant", "lead")) else 0
        pitches = [n.pitch for n in notas if n.pitch >= 36]
        progs = {n.program for n in notas}
        eh_efeito = all(p >= 112 for p in progs)
        variedade = len(set(pitches))
        valido_melodico = 1 if (not eh_efeito and variedade >= 5 and len(pitches) >= 25) else 0

        hits_lrc = 0
        if mapa is not None and tempos_lrc_s:
            starts_s = sorted(mapa.para_segundos(n.start_tick) for n in notas)
            for tl in tempos_lrc_s:
                idx = bisect.bisect_left(starts_s, tl)
                if any(0 <= j < len(starts_s) and abs(starts_s[j] - tl) <= 0.25 for j in (idx - 1, idx)):
                    hits_lrc += 1

        ordenada = sorted(notas, key=lambda n: (n.start_tick, -n.pitch))
        sobreposicoes = sum(
            1 for i in range(1, len(ordenada))
            if ordenada[i].start_tick < ordenada[i - 1].end_tick - tol_tick_mono
        )
        monofonico = 1 if sobreposicoes <= 0.15 * len(ordenada) else 0
        dur_med = (
            float(np.median([mapa.para_segundos(n.end_tick) - mapa.para_segundos(n.start_tick) for n in ordenada]))
            if mapa is not None else 0.2
        )
        dur_vocal = 1 if dur_med >= 0.09 else 0
        prog_vocal = 1 if any(52 <= p <= 54 or 64 <= p <= 87 for p in progs) else 0
        med = float(np.median(pitches)) if pitches else 0.0
        faixa_vocal = 1 if 48 <= med <= 84 else 0
        return (bonus_nome, valido_melodico, hits_lrc, monofonico, dur_vocal, prog_vocal, faixa_vocal, len(pitches))

    ti, ch, _, notas = max(candidatos, key=pontuacao_sem_letra)
    return ti, ch, notas


def _deslocamento_oitava_trilha_aguda(
    notas_trilha: tuple[_MidiNote, ...],
    midi_min: int,
    midi_max: int,
) -> int:
    """Detecta trilhas vocais gravadas 1 oitava acima (ex.: flauta/calliope lead) e baixa -12 st."""
    pitches = [n.pitch for n in notas_trilha if n.pitch >= 36]
    if not pitches:
        return 0
    med = float(np.median(pitches))
    p_min = min(pitches)
    p_max = max(pitches)
    if (p_min - 12) < midi_min:
        return 0
    # Se o topo excede `midi_max` (evita dobra isolada de notas do clímax) ou a mediana
    # está inteira 1 oitava acima da região vocal natural, desloca a trilha inteira -12 st.
    if (p_max > midi_max and med >= 68.0) or (med >= 76.0 and p_min >= 60):
        return -12
    return 0


def _normalizar_notas_monofonicas(
    notas_trilha: tuple[_MidiNote, ...],
    mapa: _MapaTempo,
    *,
    offset_s: float,
    midi_min: int,
    midi_max: int,
    semitons: int = 0,
) -> tuple[ReferenceNote, ...]:
    validas = [n for n in notas_trilha if n.pitch >= 36]
    if not validas:
        validas = list(notas_trilha)
    # Converte para segundos e ordena por início (e menor altura primeiro para agrupar acordes).
    oitava_trilha = _deslocamento_oitava_trilha_aguda(notas_trilha, midi_min, midi_max)
    desloc = int(semitons) + oitava_trilha
    brutas = sorted(
        ((mapa.para_segundos(n.start_tick) + offset_s,
          mapa.para_segundos(n.end_tick) + offset_s,
          n.pitch + desloc)
         for n in validas
         if mapa.para_segundos(n.end_tick) - mapa.para_segundos(n.start_tick) >= 0.01),
        key=lambda x: (x[0], x[2]),
    )
    # Agrupa ataques simultâneos (acordes/harmonias/dobras de oitava na trilha vocal).
    grupos: list[list[tuple[float, float, int]]] = []
    for item in brutas:
        if grupos and abs(item[0] - grupos[-1][0][0]) <= 0.025:
            grupos[-1].append(item)
        else:
            grupos.append([item])

    # Referência da região vocal principal: mediana das notas não-simultâneas.
    solo_pitches = [g[0][2] for g in grupos if len(g) == 1]
    all_pitches = [it[2] for g in grupos for it in g]
    med_mono = float(np.median(solo_pitches or all_pitches)) if all_pitches else 64.0

    # Reduz acordes mantendo continuidade melódica e preferindo a voz principal
    # (normalmente a nota mais grave em harmonias de 3ª/5ª/oitava acima).
    sem_acorde: list[tuple[float, float, int]] = []
    prev_pitch = med_mono
    for g in grupos:
        if len(g) == 1:
            escolhida = g[0]
        else:
            g_ord = sorted(g, key=lambda x: x[2])
            escolhida = min(
                enumerate(g_ord),
                key=lambda pair: (
                    abs(pair[1][2] - prev_pitch)
                    + 0.35 * abs(pair[1][2] - med_mono)
                    + 1.8 * pair[0]
                ),
            )[1]
        sem_acorde.append(escolhida)
        prev_pitch = float(escolhida[2])

    # Ajusta eventuais notas fora da faixa operacional [midi_min, midi_max] por oitavas.
    ajustadas: list[tuple[float, float, int]] = []
    for ini, fim, pitch in sem_acorde:
        m = pitch
        while m < midi_min and m + 12 <= midi_max:
            m += 12
        while m > midi_max and m - 12 >= midi_min:
            m -= 12
        m = min(max(m, midi_min), midi_max)
        if ajustadas and ini < ajustadas[-1][1]:
            ini_ant, fim_ant, m_ant = ajustadas[-1]
            if ini - ini_ant >= DURACAO_MIN_NOTA_S:
                ajustadas[-1] = (ini_ant, ini, m_ant)
            else:
                ajustadas[-1] = (ini_ant, max(fim_ant, fim), m)
                continue
        if fim - ini >= DURACAO_MIN_NOTA_S:
            ajustadas.append((ini, fim, m))

    # Une segmentos contíguos da mesma classe de altura em uma única sustentação.
    fundidas: list[list] = []
    for ini, fim, m in ajustadas:
        if fundidas:
            ant = fundidas[-1]
            gap = ini - ant[1]
            if gap <= EPS_CONTIGUO_S and (m % 12) == (ant[2] % 12):
                ant[1] = max(ant[1], fim)
                continue
            if gap < 0:
                ini = ant[1]
                if fim - ini < DURACAO_MIN_NOTA_S:
                    continue
        fundidas.append([ini, fim, m])

    return tuple(ReferenceNote(round(ini, 6), round(fim, 6), int(m))
                 for ini, fim, m in fundidas if fim > ini + 1e-4)


_RE_CREDITO_LETRA = re.compile(
    r"(all rights reserved|midi\s+by|sync(?:h)?ro(?:nized)?\s+by|karaoke\s+by|"
    r"remix(?:ed)?\b.*\bby|sequenced\s+by|arranged\s+by|copyright\b|https?://|www\.)",
    re.IGNORECASE,
)


def _eh_credito_letra(texto: str) -> bool:
    t = texto.strip()
    if not t or not any(ch.isalnum() for ch in t):
        return True
    return bool(_RE_CREDITO_LETRA.search(t))


def _filtrar_notas_sem_letra(
    notas_ref: tuple[ReferenceNote, ...],
    frases: tuple[LyricPhrase, ...],
    margem_antes_s: float = 0.8,
    margem_depois_s: float = 1.2,
) -> tuple[ReferenceNote, ...]:
    """Remove notas puramente instrumentais vazadas na trilha vocal quando há letra `.kar`."""
    if not notas_ref or len(frases) < 5:
        return notas_ref
    janelas = [(fr.start_s - margem_antes_s, fr.end_s + margem_depois_s) for fr in frases]
    filtradas = tuple(
        n for n in notas_ref
        if any(a <= n.start_s <= b for a, b in janelas)
    )
    if len(filtradas) >= int(0.70 * len(notas_ref)):
        return filtradas
    return notas_ref


def _detectar_canais_vocais_duplicados(
    ppqn: int,
    tracks: list[_MidiTrack],
    vocal_key: tuple[int, int],
    notas_vocal: tuple[_MidiNote, ...],
) -> set[tuple[int, int]]:
    """Detecta trilhas/canais que duplicam a melodia vocal (ex.: backing/synth guia) para mutar."""
    mutados: set[tuple[int, int]] = {vocal_key}
    if not notas_vocal:
        return mutados
    v_starts = sorted(n.start_tick for n in notas_vocal)
    tol = max(1, ppqn // 8)
    tol_poly = max(1, ppqn // 16)
    progs_guia = {52, 53, 54, 73, 74, 75, 80, 81, 82, 85, 88}

    for tr in tracks:
        if not tr.notes:
            continue
        por_canal: dict[int, list[_MidiNote]] = {}
        for n in tr.notes:
            if n.channel != 9:
                por_canal.setdefault(n.channel, []).append(n)
        nome_l = tr.name.lower()
        nome_vocal = any(k in nome_l for k in ("voc", "voice", "back", "choir", "melod"))
        for ch, lst in por_canal.items():
            chave = (tr.index, ch)
            if chave == vocal_key:
                continue
            if len(lst) < 20 or len(lst) > int(1.65 * len(notas_vocal)):
                continue
            pitches = [n.pitch for n in lst if n.pitch >= 36]
            if not pitches or float(np.median(pitches)) < 48.0:
                continue
            ord_n = sorted(lst, key=lambda n: (n.start_tick, -n.pitch))
            sobrepos = sum(
                1 for i in range(1, len(ord_n))
                if ord_n[i].start_tick < ord_n[i - 1].end_tick - tol_poly
            )
            if not nome_vocal and sobrepos > 0.55 * len(ord_n):
                continue
            matches = 0
            for n in lst:
                idx = bisect.bisect_left(v_starts, n.start_tick)
                if any(0 <= j < len(v_starts) and abs(v_starts[j] - n.start_tick) <= tol for j in (idx - 1, idx)):
                    matches += 1
            razao = matches / len(notas_vocal)
            progs = {n.program for n in lst}
            eh_prog_guia = bool(progs & progs_guia)
            eh_acomp = bool(progs) and all(p <= 31 or 48 <= p <= 51 for p in progs)
            if razao >= 0.55 and (nome_vocal or (not eh_acomp and (eh_prog_guia or razao >= 0.78))):
                mutados.add(chave)
    return mutados


def _calcular_fim_efetivo_s(
    tracks: list[_MidiTrack],
    mapa: _MapaTempo,
    ultimo_vocal_s: float,
) -> float:
    """Evita caudas quebradas onde uma única trilha fica em loop depois que a banda inteira parou."""
    fins = sorted(
        mapa.para_segundos(max(n.end_tick for n in tr.notes))
        for tr in tracks
        if tr.notes
    )
    if not fins:
        return ultimo_vocal_s
    fim_max = fins[-1]
    if len(fins) >= 4:
        segundo_fim = fins[-2]
        if fim_max - segundo_fim > 25.0 and fim_max - ultimo_vocal_s > 25.0:
            return max(segundo_fim, ultimo_vocal_s) + 1.0
    return fim_max


def _construir_frases_letra(
    eventos_letra: list[tuple[int, str]],
    notas_vocais: tuple[_MidiNote, ...],
    mapa: _MapaTempo,
    offset_s: float,
    duracao_s: float,
) -> tuple[LyricPhrase, ...]:
    if not eventos_letra:
        return ()
    # Mapeia ticks das notas vocais para estimar duração natural de cada sílaba.
    pares_nota = sorted((mapa.para_segundos(n.start_tick) + offset_s,
                         mapa.para_segundos(n.end_tick) + offset_s)
                        for n in notas_vocais)
    inicios_nota = [a for a, _ in pares_nota]

    brutos: list[tuple[float, str, bool]] = []
    for tk, raw in eventos_letra:
        if not raw:
            continue
        t = mapa.para_segundos(tk) + offset_s
        quebra = raw.startswith(("/", "\\", "\n", "\r"))
        texto = raw.lstrip("/\\").replace("\r", "").replace("\n", "").replace("_", " ")
        if texto.strip() == "*":
            continue
        if not texto and not quebra:
            continue
        if not texto and quebra:
            brutos.append((t, "", True))
            continue
        brutos.append((t, texto, quebra))

    # Constrói frases agrupadas por quebra de linha ou pausa longa (> 2.2 s).
    frases_tokens: list[list[tuple[float, float, str]]] = []
    atual: list[tuple[float, float, str]] = []
    t_anterior: float | None = None
    for idx, (t, texto, quebra) in enumerate(brutos):
        if quebra or (t_anterior is not None and t - t_anterior > 2.2) or len(atual) >= 14:
            if atual:
                frases_tokens.append(atual)
                atual = []
        if not texto:
            continue
        if t >= duracao_s - 0.1:
            continue
        # Duração da sílaba: limitada pelo próximo token e pela duração da nota correspondente.
        prox_t = duracao_s
        for j in range(idx + 1, len(brutos)):
            if brutos[j][1]:
                prox_t = brutos[j][0]
                break
        ni = bisect.bisect_left(inicios_nota, t - 0.08)
        fim_nota = None
        if ni < len(pares_nota) and abs(pares_nota[ni][0] - t) <= 0.12:
            fim_nota = pares_nota[ni][1]
        fim = min(prox_t, fim_nota) if fim_nota is not None else min(prox_t, t + 0.55)
        fim = max(t + 0.06, min(fim, duracao_s))
        atual.append((t, fim, texto))
        t_anterior = t
    if atual:
        frases_tokens.append(atual)

    frases: list[LyricPhrase] = []
    for lista in frases_tokens:
        texto_frase = "".join(txt for _, _, txt in lista).strip()
        if _eh_credito_letra(texto_frase):
            continue
        p_idx = len(frases)
        tokens = tuple(LyricToken(round(a, 6), round(b, 6), txt, phrase_index=p_idx)
                       for a, b, txt in lista)
        frases.append(LyricPhrase(p_idx, tokens[0].start_s, tokens[-1].end_s, tokens))
    return tuple(frases)


# --------------------------------------------------------------------------
# Síntese vetorial das trilhas instrumentais (sem vocal principal)
# --------------------------------------------------------------------------

def estimar_tom_tracks(tracks: list[_MidiTrack], mapa: _MapaTempo) -> tuple[int, bool]:
    """Estima `(tonica_pc, is_minor)` de um arquivo MIDI ponderando duração e registros."""
    hist = [0.0] * 12
    for tr in tracks:
        for nota in tr.notes:
            if nota.channel == 9:
                continue
            dur = max(0.05, min(2.0, mapa.para_segundos(nota.end_tick) - mapa.para_segundos(nota.start_tick)))
            peso = 0.5 if (32 <= nota.program <= 39 or nota.pitch < 48) else 1.0
            hist[nota.pitch % 12] += dur * peso
    return estimar_tom_histograma(hist)


def estimar_tom_midi(caminho: Path) -> tuple[int, bool]:
    ppqn, tempos, tracks = _ler_smf(caminho)
    return estimar_tom_tracks(tracks, _MapaTempo(ppqn, tempos))


def transpor_pcm_wav(pcm: np.ndarray, semitons: int) -> np.ndarray:
    """Transpõe PCM float32 mono mantendo duração via phase vocoder e reamostragem."""
    desloc = int(semitons)
    if desloc == 0 or len(pcm) == 0:
        return pcm
    ratio = 2.0 ** (desloc / 12.0)
    n_fft = 1024
    hop_a = 256
    hop_s = max(64, int(round(hop_a / ratio)))
    win = np.hanning(n_fft)
    x = pcm.astype(np.float64, copy=False)
    pad = np.zeros(n_fft, dtype=np.float64)
    buf = np.concatenate([pad, x, pad])
    n_frames = 1 + max(0, (len(buf) - n_fft) // hop_a)
    omega = 2.0 * np.pi * np.arange(n_fft // 2 + 1) * hop_a / n_fft
    fase_acum = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    fase_ant = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    out = np.zeros(n_frames * hop_s + n_fft, dtype=np.float64)
    norm = np.zeros_like(out)
    for k in range(n_frames):
        ini_a = k * hop_a
        spec = np.fft.rfft(buf[ini_a:ini_a + n_fft] * win)
        mag = np.abs(spec)
        fase = np.angle(spec)
        if k == 0:
            fase_acum = fase.copy()
        else:
            delta = fase - fase_ant - omega
            delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
            fase_acum += (omega + delta) * (hop_s / hop_a)
        fase_ant = fase
        frame = np.fft.irfft(mag * np.exp(1j * fase_acum), n=n_fft) * win
        ini_s = k * hop_s
        out[ini_s:ini_s + n_fft] += frame
        norm[ini_s:ini_s + n_fft] += win * win
    mask = norm > 1e-8
    out[mask] /= norm[mask]
    p_s = int(round(n_fft * hop_s / hop_a))
    trecho = out[p_s:p_s + int(round(len(x) * hop_s / hop_a))]
    if len(trecho) < 2:
        return pcm.copy()
    idx_orig = np.linspace(0.0, len(trecho) - 1, num=len(pcm))
    y = np.interp(idx_orig, np.arange(len(trecho)), trecho)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def _sintetizar_acompanhamento(
    tracks: list[_MidiTrack],
    vocal_key: tuple[int, int],
    mapa: _MapaTempo,
    offset_s: float,
    duracao_s: float,
    taxa: int = 16_000,
    semitons: int = 0,
    incluir_guia: bool = False,
    oitava_guia: int = 0,
    canais_mutados: set[tuple[int, int]] | None = None,
) -> np.ndarray:
    total = int(round(duracao_s * taxa))
    audio = np.zeros(total, dtype=np.float64)
    rng = np.random.default_rng(42)
    mutados = canais_mutados if canais_mutados is not None else {vocal_key}

    for tr in tracks:
        if not tr.notes:
            continue
        for nota in tr.notes:
            chave_canal = (tr.index, nota.channel)
            eh_vocal = chave_canal == vocal_key
            if eh_vocal:
                if not incluir_guia:
                    continue
            elif chave_canal in mutados and not incluir_guia:
                continue
            ini = mapa.para_segundos(nota.start_tick) + offset_s
            fim = mapa.para_segundos(nota.end_tick) + offset_s
            a = max(0, int(round(ini * taxa)))
            z = min(total, int(round(fim * taxa)))
            if z <= a:
                continue
            amp = (nota.velocity / 127.0)
            if nota.channel == 9:
                # Percussão simples (bumbo / caixa / chimbal).
                n = min(z - a, int(0.14 * taxa))
                tt = np.arange(n, dtype=np.float64) / taxa
                if nota.pitch in (35, 36):  # Kick
                    freq = 115.0 * np.exp(-tt / 0.03) + 45.0
                    fase = 2 * np.pi * np.cumsum(freq) / taxa
                    audio[a:a + n] += 0.22 * amp * np.sin(fase) * np.exp(-tt / 0.07)
                elif nota.pitch in (38, 40):  # Snare
                    ruido = rng.standard_normal(n)
                    corpo = np.sin(2 * np.pi * 185.0 * tt)
                    audio[a:a + n] += 0.14 * amp * (0.7 * ruido + 0.5 * corpo) * np.exp(-tt / 0.045)
                else:  # Hi-hat / pratos
                    m = min(n, int(0.05 * taxa))
                    ruido = np.diff(rng.standard_normal(m + 1))
                    audio[a:a + m] += 0.05 * amp * ruido * np.exp(-tt[:m] / 0.015)
                continue

            # Instrumentos melódicos / harmônicos.
            n = z - a
            tt = np.arange(n, dtype=np.float64) / taxa
            nota_pitch = nota.pitch + int(semitons) + (int(oitava_guia) if eh_vocal else 0)
            f = 440.0 * (2.0 ** ((nota_pitch - 69) / 12.0))
            if f >= taxa * 0.45:
                continue
            atk = min(int(0.015 * taxa), max(1, n // 4))
            rel = min(int(0.040 * taxa), max(1, n // 3))
            env = np.ones(n, dtype=np.float64)
            env[:atk] = np.linspace(0.0, 1.0, atk)
            env[-rel:] = np.linspace(1.0, 0.0, rel)
            # Baixo (32..39) mais fundamental; voz-guia com flauta/timbre destacado.
            is_bass = (not eh_vocal) and (32 <= nota.program <= 39 or nota_pitch < 48)
            if eh_vocal:
                onda = np.sin(2 * np.pi * f * tt) + 0.18 * np.sin(4 * np.pi * f * tt)
                ganho = 0.12
            elif is_bass:
                onda = np.sin(2 * np.pi * f * tt) + 0.25 * np.sin(4 * np.pi * f * tt)
                ganho = 0.095
            else:
                onda = (np.sin(2 * np.pi * f * tt)
                        + 0.35 * np.sin(4 * np.pi * f * tt)
                        + 0.15 * np.sin(6 * np.pi * f * tt)) * np.exp(-tt / 1.4)
                ganho = 0.055
            audio[a:z] += ganho * amp * env * onda

    pico = float(np.max(np.abs(audio))) if total else 0.0
    if pico > 0.55:
        audio *= 0.55 / pico
    return _preparar_pcm(audio.astype(np.float32))


def misturar_voz_guia(pcm: np.ndarray, melodia: Melody, taxa: int = 16_000) -> np.ndarray:
    """Adiciona uma melodia-guia suave sobre PCM existente para conferência auditiva."""
    audio = pcm.astype(np.float64, copy=True)
    total = len(audio)
    for nota in melodia.notes:
        a = max(0, int(round(nota.start_s * taxa)))
        z = min(total, int(round(nota.end_s * taxa)))
        if z <= a:
            continue
        n = z - a
        tt = np.arange(n, dtype=np.float64) / taxa
        f = melodia.tuning_a4_hz * (2.0 ** ((nota.midi_note - 69) / 12.0))
        atk = min(int(0.015 * taxa), max(1, n // 4))
        rel = min(int(0.030 * taxa), max(1, n // 3))
        env = np.ones(n, dtype=np.float64)
        env[:atk] = np.linspace(0.0, 1.0, atk)
        env[-rel:] = np.linspace(1.0, 0.0, rel)
        audio[a:z] += 0.10 * env * np.sin(2.0 * np.pi * f * tt)
    pico = float(np.max(np.abs(audio))) if total else 0.0
    if pico > 0.75:
        audio *= 0.75 / pico
    return _preparar_pcm(audio.astype(np.float32))


# --------------------------------------------------------------------------
# API pública de carregamento e catálogo
# --------------------------------------------------------------------------

def carregar_midi_karaoke(
    caminho: Path,
    *,
    tuning_a4_hz: float = 440.0,
    midi_min: int = 40,
    midi_max: int = 83,
    primeira_nota_min_s: float = 0.25,
    taxa: int = 16_000,
    wav_externo: Path | None = None,
    usar_cache: bool = True,
    semitons: int = 0,
    incluir_guia: bool = False,
) -> tuple[Melody, np.ndarray]:
    """Carrega um `.mid`/`.kar` e devolve `(Melody, acompanhamento_float32)`."""
    ppqn, tempos, tracks = _ler_smf(caminho)
    mapa = _MapaTempo(ppqn, tempos)
    eventos_letra = _coletar_eventos_letra(tracks)
    lrc_path = caminho.with_suffix(".lrc")
    tempos_lrc_s = tuple(t for t, _ in _ler_linhas_lrc(lrc_path)) if not eventos_letra else ()
    vocal_tr_idx, vocal_ch, notas_canal_vocal = _selecionar_canal_vocal(
        ppqn, tracks, eventos_letra, mapa=mapa, tempos_lrc_s=tempos_lrc_s,
    )

    # Garante margem mínima antes da primeira nota vocal.
    notas_brutas = [n for n in notas_canal_vocal if n.pitch >= 36] or list(notas_canal_vocal)
    if not notas_brutas:
        raise ValueError(f"Trilha vocal vazia em {caminho}")
    t_primeiro = min(mapa.para_segundos(n.start_tick) for n in notas_brutas)
    t_ultimo_vocal = max(mapa.para_segundos(n.end_tick) for n in notas_brutas)
    offset_s = max(0.0, primeira_nota_min_s - t_primeiro)

    fim_efetivo_s = _calcular_fim_efetivo_s(tracks, mapa, t_ultimo_vocal)
    duracao_s = max(fim_efetivo_s + offset_s + 0.5, 1.0)
    # Arredonda duração para número exato de amostras em `taxa`.
    total_amostras = int(round(duracao_s * taxa))
    duracao_s = total_amostras / taxa

    desloc = int(semitons)
    oitava_guia = _deslocamento_oitava_trilha_aguda(notas_canal_vocal, midi_min, midi_max)
    notas_ref = _normalizar_notas_monofonicas(
        notas_canal_vocal, mapa, offset_s=offset_s, midi_min=midi_min, midi_max=midi_max,
        semitons=desloc,
    )
    if not notas_ref:
        raise ValueError(f"Nenhuma nota vocal válida extraída de {caminho}")

    frases = _construir_frases_letra(eventos_letra, notas_canal_vocal, mapa, offset_s, duracao_s)
    if frases:
        notas_ref = _filtrar_notas_sem_letra(notas_ref, frases)
    else:
        frases = _carregar_lrc(lrc_path, notas_ref=notas_ref, duracao_s=duracao_s, offset_s=offset_s)

    titulo = _extrair_titulo_kar(tracks, caminho.stem)
    slug = re.sub(r"[^a-z0-9]+", "-", caminho.stem.lower()).strip("-") or "midi"
    melodia = Melody(
        song_id=f"midi-{slug}",
        title=titulo,
        duration_s=duracao_s,
        tuning_a4_hz=tuning_a4_hz,
        notes=notas_ref,
        schema_version="0.1",
        lyrics=frases,
    )

    if wav_externo is not None and wav_externo.is_file():
        pcm = carregar_wav(wav_externo, taxa=taxa)
        if desloc:
            pcm = transpor_pcm_wav(pcm, desloc)
        if incluir_guia:
            pcm = misturar_voz_guia(pcm, melodia, taxa=taxa)
        return melodia, pcm

    canais_mutados = _detectar_canais_vocais_duplicados(
        ppqn, tracks, (vocal_tr_idx, vocal_ch), notas_canal_vocal,
    )
    stat = caminho.stat()
    chave = hashlib.sha1(
        f"v2:{caminho.name}:{stat.st_size}:{stat.st_mtime_ns}:{taxa}:k{desloc}:g{int(incluir_guia)}:o{oitava_guia}".encode()
    ).hexdigest()[:12]
    cache_wav = caminho.parent / ".cache" / f"{slug}_{chave}.wav"
    if usar_cache and cache_wav.is_file():
        try:
            pcm = carregar_wav(cache_wav, taxa=taxa)
            if len(pcm) == total_amostras:
                return melodia, pcm
        except Exception:
            pass

    pcm = _sintetizar_acompanhamento(
        tracks, (vocal_tr_idx, vocal_ch), mapa, offset_s, duracao_s,
        taxa=taxa, semitons=desloc, incluir_guia=incluir_guia, oitava_guia=oitava_guia,
        canais_mutados=canais_mutados,
    )
    if usar_cache:
        cache_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(cache_wav, pcm, taxa, subtype="PCM_16")
    return melodia, pcm


def _encontrar_capa(assets_dir: Path, arq: Path) -> Path | None:
    covers_dir = assets_dir / "covers"
    for pasta in (covers_dir, arq.parent):
        if not pasta.is_dir():
            continue
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            cand = pasta / f"{arq.stem}{ext}"
            if cand.is_file():
                return cand
    return None


def _tom_json_seguro(arq: Path) -> tuple[int, bool] | None:
    from src.music import carregar_melodia
    try:
        return estimar_tom_melodia(carregar_melodia(arq))
    except Exception:
        return None


def _tom_midi_seguro(arq: Path) -> tuple[int, bool] | None:
    try:
        return estimar_tom_midi(arq)
    except Exception:
        return None


def listar_musicas(assets_dir: Path) -> list[SongEntry]:
    """Descobre `assets/melody.json` + músicas em `assets/songs/*.{kar,mid,midi,json}`."""
    entradas: list[SongEntry] = []
    demo_json = assets_dir / "melody.json"
    demo_wav = assets_dir / "demo.wav"
    if demo_json.is_file() and demo_wav.is_file():
        entradas.append(SongEntry("demo-pds-01", "Melodia de Demonstração PDS",
                                  demo_json, "json", demo_wav, _encontrar_capa(assets_dir, demo_json),
                                  _tom_json_seguro(demo_json)))

    songs_dir = assets_dir / "songs"
    if songs_dir.is_dir():
        for arq in sorted(songs_dir.iterdir(), key=lambda p: p.name.lower()):
            if not arq.is_file():
                continue
            ext = arq.suffix.lower()
            if ext in (".kar", ".mid", ".midi"):
                wav_par = arq.with_suffix(".wav")
                slug = re.sub(r"[^a-z0-9]+", "-", arq.stem.lower()).strip("-") or "midi"
                entradas.append(SongEntry(
                    song_id=f"midi-{slug}",
                    title=arq.stem,
                    path=arq,
                    kind="midi",
                    wav_path=wav_par if wav_par.is_file() else None,
                    cover_path=_encontrar_capa(assets_dir, arq),
                    original_key=_tom_midi_seguro(arq),
                ))
            elif ext == ".json":
                wav_par = arq.with_suffix(".wav")
                if wav_par.is_file():
                    entradas.append(SongEntry(arq.stem, arq.stem, arq, "json", wav_par,
                                              _encontrar_capa(assets_dir, arq),
                                              _tom_json_seguro(arq)))
    return entradas


def carregar_entrada_musica(entrada: SongEntry, config) -> tuple[Melody, np.ndarray]:
    """Carrega qualquer `SongEntry` (JSON+WAV ou MIDI/KAR) usando `Config`."""
    from src.music import carregar_melodia, validar_duracao_pcm

    desloc = int(getattr(config, "key_shift", 0))
    guia = bool(getattr(config, "guide_enabled", False))
    if entrada.kind == "midi":
        melodia, pcm = carregar_midi_karaoke(
            entrada.path,
            tuning_a4_hz=config.tuning_a4_hz,
            midi_min=config.midi_min,
            midi_max=config.midi_max,
            primeira_nota_min_s=config.primeira_nota_min_s,
            taxa=config.taxa,
            wav_externo=entrada.wav_path,
            semitons=desloc,
            incluir_guia=guia,
        )
        validar_duracao_pcm(melodia, len(pcm), config.taxa)
        return melodia, pcm

    melodia = carregar_melodia(
        entrada.path,
        tuning_a4_hz=config.tuning_a4_hz,
        midi_min=config.midi_min,
        midi_max=config.midi_max,
        primeira_nota_min_s=config.primeira_nota_min_s,
    )
    if entrada.wav_path is None:
        raise ValueError(f"Arquivo WAV de acompanhamento ausente para {entrada.path}.")
    pcm = carregar_wav(entrada.wav_path, taxa=config.taxa)
    if desloc:
        melodia = transpor_melodia(melodia, desloc, midi_min=config.midi_min, midi_max=config.midi_max)
        pcm = transpor_pcm_wav(pcm, desloc)
    if guia:
        pcm = misturar_voz_guia(pcm, melodia, taxa=config.taxa)
    validar_duracao_pcm(melodia, len(pcm), config.taxa)
    return melodia, pcm
