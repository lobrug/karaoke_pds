"""Comparação experimental entre YIN, HPS e autocorrelação e medição sustentada.

Uso:
    python -m experiments.compare_pitch
    python -m experiments.compare_pitch --json-out resultado_experimento.json

Reutiliza `src.pitch` (`PreProcessadorAudio`, `EstimadorYIN`, `PublicadorPitchFrame`)
e `src.contracts` sem depender de `runtime` ou `ui`. Avalia o erro musical
absoluto (`d_abs`, sem dobramento de oitava) em sinais limpos e ruidosos.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import scipy

from src.contracts import PitchFrame
from src.pitch import (F0_MAX_HZ, F0_MIN_HZ, LIMIAR_ENERGIA_DBFS, SALTO,
                       TAMANHO_JANELA, TAXA, EstimadorYIN, JanelaAudio,
                       PreProcessadorAudio, PublicadorPitchFrame, ResultadoYIN)


SEMENTE_PADRAO = 20261128


def erro_musical_absoluto_cents(f_estimada: float, f_ref: float) -> float:
    """d_abs = 1200 * log2(f_est / f_ref); preserva erros de oitava."""
    return 1200.0 * math.log2(f_estimada / f_ref)


def _interpolar_parabola(valores: np.ndarray, idx: int) -> tuple[float, float]:
    if idx <= 0 or idx >= len(valores) - 1:
        return float(idx), float(valores[idx])
    esq, centro, dir_ = float(valores[idx - 1]), float(valores[idx]), float(valores[idx + 1])
    denom = esq - 2.0 * centro + dir_
    if denom >= 0 or not math.isfinite(denom):
        return float(idx), centro
    desloc = 0.5 * (esq - dir_) / denom
    if abs(desloc) > 1.0:
        return float(idx), centro
    return float(idx) + desloc, centro - 0.25 * (esq - dir_) * desloc


# --------------------------------------------------------------------------
# Estimadores alternativos de referência (Autocorrelação normalizada e HPS)
# --------------------------------------------------------------------------

class EstimadorAutocorrelacao:
    """Autocorrelação normalizada (NSDF/ACF) no domínio do tempo."""

    def __init__(self, taxa: int = TAXA, tamanho_janela: int = TAMANHO_JANELA,
                 frequencia_min: float = F0_MIN_HZ, frequencia_max: float = F0_MAX_HZ,
                 limiar_acf: float = 0.70,
                 limiar_energia_dbfs: float = LIMIAR_ENERGIA_DBFS) -> None:
        self.taxa = int(taxa)
        self.tamanho_janela = int(tamanho_janela)
        self.frequencia_min = float(frequencia_min)
        self.frequencia_max = float(frequencia_max)
        self.limiar_acf = float(limiar_acf)
        self.limiar_rms = 10.0 ** (float(limiar_energia_dbfs) / 20.0)
        self._lag_min = max(2, int(math.floor(self.taxa / self.frequencia_max)))
        self._lag_max = int(math.ceil(self.taxa / self.frequencia_min))

    def processar_janela(self, janela: JanelaAudio) -> ResultadoYIN:
        dados = dict(session_id=janela.session_id, stream_id=janela.stream_id,
                     sequencia=janela.sequencia, indice_inicial=janela.indice_inicial,
                     tempo_centro_relativo_s=janela.tempo_centro_relativo_s)
        if janela.rms < self.limiar_rms:
            return ResultadoYIN(**dados, f0_hz=None, is_voiced=False,
                                confidence=0.0, motivo="energia_insuficiente")

        x = janela.pcm.astype(np.float64)
        x = x - np.mean(x)
        n = len(x)
        nfft = 1 << (2 * n - 1).bit_length()
        spec = np.fft.rfft(x, n=nfft)
        acf = np.fft.irfft(spec * np.conj(spec), n=nfft)[:self._lag_max + 2]
        e_cum = np.concatenate(([0.0], np.cumsum(x * x)))
        lags = np.arange(0, self._lag_max + 2)
        denom = np.sqrt(np.maximum(e_cum[n - lags] * (e_cum[n] - e_cum[lags]), 1e-20))
        norm = acf / denom

        sub = norm[self._lag_min - 1:self._lag_max + 2]
        melhor_idx = None
        melhor_val = -1.0
        for k in range(1, len(sub) - 1):
            if sub[k] >= sub[k - 1] and sub[k] > sub[k + 1] and sub[k] >= self.limiar_acf:
                if sub[k] > melhor_val:
                    melhor_val = float(sub[k])
                    melhor_idx = (self._lag_min - 1) + k
                    if melhor_val >= 0.85:
                        break

        if melhor_idx is None:
            conf = float(np.clip(np.max(norm[self._lag_min:self._lag_max + 1]), 0.0, 1.0))
            return ResultadoYIN(**dados, f0_hz=None, is_voiced=False,
                                confidence=conf, motivo="sem_pico_acf")

        periodo, pico = _interpolar_parabola(norm, melhor_idx)
        f0 = self.taxa / periodo
        conf = float(np.clip(pico, 0.0, 1.0))
        if not math.isfinite(f0) or not self.frequencia_min <= f0 <= self.frequencia_max:
            return ResultadoYIN(**dados, f0_hz=None, is_voiced=False,
                                confidence=conf, motivo="fora_da_faixa")
        return ResultadoYIN(**dados, f0_hz=float(f0), is_voiced=True, confidence=conf)


class EstimadorHPS:
    """Harmonic Product Spectrum com janela de Hann e FFT com zero-padding."""

    def __init__(self, taxa: int = TAXA, tamanho_janela: int = TAMANHO_JANELA,
                 frequencia_min: float = F0_MIN_HZ, frequencia_max: float = F0_MAX_HZ,
                 harmonicos: int = 4, nfft: int = 8192, razao_pico_mediana: float = 12.0,
                 limiar_energia_dbfs: float = LIMIAR_ENERGIA_DBFS) -> None:
        self.taxa = int(taxa)
        self.tamanho_janela = int(tamanho_janela)
        self.frequencia_min = float(frequencia_min)
        self.frequencia_max = float(frequencia_max)
        self.harmonicos = int(harmonicos)
        self.nfft = int(nfft)
        self.razao_pico_mediana = float(razao_pico_mediana)
        self.limiar_rms = 10.0 ** (float(limiar_energia_dbfs) / 20.0)
        self._hann = np.hanning(self.tamanho_janela).astype(np.float64)
        self._df = self.taxa / self.nfft
        self._k_min = max(1, int(math.ceil(self.frequencia_min / self._df)))
        self._k_max = int(math.floor(self.frequencia_max / self._df))

    def processar_janela(self, janela: JanelaAudio) -> ResultadoYIN:
        dados = dict(session_id=janela.session_id, stream_id=janela.stream_id,
                     sequencia=janela.sequencia, indice_inicial=janela.indice_inicial,
                     tempo_centro_relativo_s=janela.tempo_centro_relativo_s)
        if janela.rms < self.limiar_rms:
            return ResultadoYIN(**dados, f0_hz=None, is_voiced=False,
                                confidence=0.0, motivo="energia_insuficiente")

        x = janela.pcm.astype(np.float64)
        x = (x - np.mean(x)) * self._hann
        mag = np.abs(np.fft.rfft(x, n=self.nfft))
        eps = 1e-12
        log_mag = np.log(mag + eps)
        hps_log = log_mag[:self._k_max + 2].copy()
        for h in range(2, self.harmonicos + 1):
            indices = np.arange(0, self._k_max + 2) * h
            validos = indices < len(log_mag)
            hps_log[validos] += log_mag[indices[validos]]
            hps_log[~validos] += math.log(eps)

        faixa = hps_log[self._k_min:self._k_max + 1]
        if len(faixa) == 0:
            return ResultadoYIN(**dados, f0_hz=None, is_voiced=False, confidence=0.0, motivo="faixa_vazia")
        k_rel = int(np.argmax(faixa))
        k_pico = self._k_min + k_rel
        mediana = float(np.median(faixa))
        ganho_linear = math.exp((float(faixa[k_rel]) - mediana) / self.harmonicos)
        conf = float(np.clip((ganho_linear - 1.0) / 30.0, 0.0, 1.0))
        if ganho_linear < self.razao_pico_mediana:
            return ResultadoYIN(**dados, f0_hz=None, is_voiced=False,
                                confidence=conf, motivo="baixa_saliencia_hps")

        k_interp, _ = _interpolar_parabola(hps_log, k_pico)
        f0 = k_interp * self._df
        if not math.isfinite(f0) or not self.frequencia_min <= f0 <= self.frequencia_max:
            return ResultadoYIN(**dados, f0_hz=None, is_voiced=False,
                                confidence=conf, motivo="fora_da_faixa")
        return ResultadoYIN(**dados, f0_hz=float(f0), is_voiced=True, confidence=conf)


# --------------------------------------------------------------------------
# Sinais de teste reproduzíveis
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CasoSinal:
    nome: str
    tipo: str  # "tom", "voz", "silencio"
    f0_ref_hz: float | None
    snr_db: float | None
    pcm: np.ndarray


def _adicionar_ruido_snr(sinal: np.ndarray, snr_db: float | None,
                         rng: np.random.Generator) -> np.ndarray:
    if snr_db is None:
        return sinal.astype(np.float32)
    pot_sinal = float(np.mean(sinal.astype(np.float64) ** 2))
    if pot_sinal <= 0:
        return sinal.astype(np.float32)
    sigma = math.sqrt(pot_sinal / (10.0 ** (snr_db / 10.0)))
    ruido = rng.normal(0.0, sigma, len(sinal))
    return np.clip(sinal + ruido, -1.0, 1.0).astype(np.float32)


def gerar_voz_harmonica(f0_hz: float, duracao_s: float = 0.64, taxa: int = TAXA,
                        amplitude: float = 0.35, vibrato_cents: float = 0.0,
                        pesos: tuple[tuple[int, float], ...] | None = None) -> np.ndarray:
    n = int(round(duracao_s * taxa))
    t = np.arange(n, dtype=np.float64) / taxa
    if vibrato_cents:
        f_inst = f0_hz * (2.0 ** (vibrato_cents * np.sin(2 * np.pi * 5.5 * t) / 1200.0))
        fase = 2 * np.pi * np.cumsum(f_inst) / taxa
    else:
        fase = 2 * np.pi * f0_hz * t
    if pesos is None:
        pesos = ((1, 1.0), (2, 0.7), (3, 0.45), (4, 0.25), (5, 0.12))
    soma = np.zeros(n, dtype=np.float64)
    norm = 0.0
    for h, w in pesos:
        if h * f0_hz < taxa / 2 * 0.95:
            soma += w * np.sin(h * fase)
            norm += w
    return (amplitude * soma / max(norm, 1.0)).astype(np.float32)


def gerar_suite_sinais(semente: int = SEMENTE_PADRAO) -> list[CasoSinal]:
    rng = np.random.default_rng(semente)
    casos: list[CasoSinal] = []
    tons = [110.0, 164.81, 220.0, 329.63, 440.0, 659.25, 880.0]
    vozes = [110.0, 146.83, 220.0, 293.66, 440.0, 587.33]
    snrs: tuple[float | None, ...] = (None, 30.0, 20.0, 10.0)
    n_tom = int(0.64 * TAXA)
    t_tom = np.arange(n_tom, dtype=np.float64) / TAXA

    for f0 in tons:
        base = (0.35 * np.sin(2 * np.pi * f0 * t_tom)).astype(np.float32)
        for snr in snrs:
            pcm = _adicionar_ruido_snr(base, snr, rng)
            casos.append(CasoSinal(f"tom_{f0:.0f}Hz_snr_{snr}", "tom", f0, snr, pcm))

    for f0 in vozes:
        pesos = ((1, 0.35), (2, 1.0), (3, 0.75), (4, 0.4), (5, 0.2)) if f0 in (146.83, 293.66) else None
        base = gerar_voz_harmonica(f0, vibrato_cents=12.0 if f0 == 220.0 else 0.0, pesos=pesos)
        for snr in snrs:
            pcm = _adicionar_ruido_snr(base, snr, rng)
            casos.append(CasoSinal(f"voz_{f0:.0f}Hz_snr_{snr}", "voz", f0, snr, pcm))

    casos.append(CasoSinal("silencio_zero", "silencio", None, None, np.zeros(n_tom, dtype=np.float32)))
    casos.append(CasoSinal("ruido_baixo_-60dBFS", "silencio", None, None,
                           rng.normal(0.0, 10 ** (-60 / 20), n_tom).astype(np.float32)))
    casos.append(CasoSinal("ruido_branco_-25dBFS", "silencio", None, None,
                           rng.normal(0.0, 10 ** (-25 / 20), n_tom).astype(np.float32)))
    return casos


# --------------------------------------------------------------------------
# Avaliação comparativa e benchmark sustentado
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class _BlocoLocal:
    session_id: str
    stream_id: str
    sequencia: int
    indice_inicial: int
    taxa: int
    pcm: np.ndarray
    status: str = ""
    descontinuidade: bool = False


def _janelar_sinal(pcm: np.ndarray, pre: PreProcessadorAudio) -> list[JanelaAudio]:
    pre.reiniciar()
    janelas: list[JanelaAudio] = []
    seq = 0
    for ini in range(0, len(pcm), SALTO):
        fatia = pcm[ini:ini + SALTO]
        if len(fatia) == 0:
            break
        janelas.extend(pre.processar_bloco(_BlocoLocal("exp", "exp", seq, ini, TAXA, fatia)))
        seq += 1
    return janelas[3:] if len(janelas) > 3 else janelas


def avaliar_metodo(nome: str, estimador, pre: PreProcessadorAudio,
                   casos: list[CasoSinal]) -> dict:
    por_grupo: dict[str, dict] = {}
    erros_globais: list[float] = []
    oitavas_globais = 0
    voiced_total = 0
    ref_voiced_total = 0
    dentro_25 = 0
    dentro_50 = 0
    falsos_silencio = 0
    janelas_silencio = 0
    tempos_ms: list[float] = []

    for caso in casos:
        janelas = _janelar_sinal(caso.pcm, pre)
        chave = f"{caso.tipo}|snr={caso.snr_db if caso.snr_db is not None else 'limpo'}"
        g = por_grupo.setdefault(chave, {"janelas": 0, "voiced": 0, "erros_abs": [],
                                         "oitavas": 0, "dentro_25": 0, "dentro_50": 0})
        for j in janelas:
            t0 = perf_counter_ns()
            res = estimador.processar_janela(j)
            tempos_ms.append((perf_counter_ns() - t0) / 1e6)
            g["janelas"] += 1

            if caso.f0_ref_hz is None:
                janelas_silencio += 1
                if res.is_voiced:
                    falsos_silencio += 1
                    g["voiced"] += 1
                continue

            ref_voiced_total += 1
            if res.is_voiced and res.f0_hz is not None:
                voiced_total += 1
                g["voiced"] += 1
                d_abs = abs(erro_musical_absoluto_cents(res.f0_hz, caso.f0_ref_hz))
                erros_globais.append(d_abs)
                g["erros_abs"].append(d_abs)
                if d_abs >= 600.0:
                    oitavas_globais += 1
                    g["oitavas"] += 1
                if d_abs <= 25.0:
                    dentro_25 += 1
                    g["dentro_25"] += 1
                if d_abs <= 50.0:
                    dentro_50 += 1
                    g["dentro_50"] += 1

    resumo_grupos = {}
    for chave, g in por_grupo.items():
        errs = np.array(g["erros_abs"], dtype=float)
        resumo_grupos[chave] = {
            "janelas": g["janelas"],
            "validade_pct": 100.0 * g["voiced"] / max(1, g["janelas"]),
            "erro_mediana_cents": float(np.median(errs)) if len(errs) else None,
            "erro_p95_cents": float(np.percentile(errs, 95)) if len(errs) else None,
            "erro_oitava_pct": 100.0 * g["oitavas"] / max(1, g["voiced"]) if g["voiced"] else 0.0,
            "dentro_25_cents_pct": 100.0 * g["dentro_25"] / max(1, g["janelas"]),
            "dentro_50_cents_pct": 100.0 * g["dentro_50"] / max(1, g["janelas"]),
        }

    errs_arr = np.array(erros_globais, dtype=float)
    t_arr = np.array(tempos_ms, dtype=float)
    return {
        "metodo": nome,
        "global_voiced": {
            "janelas_referencia": ref_voiced_total,
            "validade_pct": 100.0 * voiced_total / max(1, ref_voiced_total),
            "erro_mediana_cents": float(np.median(errs_arr)) if len(errs_arr) else None,
            "erro_p95_cents": float(np.percentile(errs_arr, 95)) if len(errs_arr) else None,
            "erro_max_cents": float(np.max(errs_arr)) if len(errs_arr) else None,
            "erro_oitava_pct": 100.0 * oitavas_globais / max(1, voiced_total),
            "dentro_25_cents_pct": 100.0 * dentro_25 / max(1, ref_voiced_total),
            "dentro_50_cents_pct": 100.0 * dentro_50 / max(1, ref_voiced_total),
        },
        "silencio_e_ruido": {
            "janelas": janelas_silencio,
            "falsos_pitches": falsos_silencio,
            "falsos_pitches_pct": 100.0 * falsos_silencio / max(1, janelas_silencio),
        },
        "custo_por_janela_ms": {
            "amostras": len(tempos_ms),
            "mediana_ms": float(np.median(t_arr)),
            "p95_ms": float(np.percentile(t_arr, 95)),
            "p99_ms": float(np.percentile(t_arr, 99)),
            "maximo_ms": float(np.max(t_arr)),
            "acima_16_ms": int(np.count_nonzero(t_arr > 16.0)),
        },
        "grupos": resumo_grupos,
    }


def benchmark_sustentado_a2_a4(saltos: int = 1000, aquecimento: int = 50) -> dict:
    """Mede o custo sustentado do pipeline completo de PDS por salto de 16 ms."""
    pub = PublicadorPitchFrame()
    pub.definir_ancoras(session_id="bench", stream_id="bench", t_adc_base=10.0, t_zero_dac=10.0)
    sinal = gerar_voz_harmonica(220.0, duracao_s=(saltos + aquecimento + 10) * SALTO / TAXA)

    @dataclass(frozen=True)
    class _BlocoA4:
        session_id: str
        stream_id: str
        sequencia: int
        indice_inicial: int
        taxa: int
        pcm: np.ndarray
        adc_bruto_s: float
        status: str = ""
        descontinuidade: bool = False
        falha_temporal: bool = False

    for i in range(aquecimento):
        pub.processar_bloco(_BlocoA4("bench", "bench", i, i * SALTO, TAXA,
                                     sinal[i * SALTO:(i + 1) * SALTO], 10.0 + i * SALTO / TAXA))

    tempos = np.empty(saltos, dtype=float)
    quadros: list[PitchFrame] = []
    for k in range(saltos):
        i = aquecimento + k
        bloco = _BlocoA4("bench", "bench", i, i * SALTO, TAXA,
                         sinal[i * SALTO:(i + 1) * SALTO], 10.0 + i * SALTO / TAXA)
        t0 = perf_counter_ns()
        quadros.extend(pub.processar_bloco(bloco))
        tempos[k] = (perf_counter_ns() - t0) / 1e6

    return {
        "saltos_medidos": saltos,
        "quadros_emitidos": len(quadros),
        "mediana_ms": float(np.median(tempos)),
        "p95_ms": float(np.percentile(tempos, 95)),
        "p99_ms": float(np.percentile(tempos, 99)),
        "maximo_ms": float(np.max(tempos)),
        "jitter_iqr_ms": float(np.percentile(tempos, 75) - np.percentile(tempos, 25)),
        "violacoes_orcamento_16ms": int(np.count_nonzero(tempos > 16.0)),
    }


def executar_experimentos(semente: int = SEMENTE_PADRAO) -> dict:
    casos = gerar_suite_sinais(semente)
    pre_comum = PreProcessadorAudio(frequencia_min=80.0, frequencia_max=1200.0)
    pre_largo_hps = PreProcessadorAudio(frequencia_min=80.0, frequencia_max=4000.0)

    resultados = [
        avaliar_metodo("YIN (IIR 80-1200 Hz, retangular)", EstimadorYIN(), pre_comum, casos),
        avaliar_metodo("ACF (IIR 80-1200 Hz, retangular)", EstimadorAutocorrelacao(), pre_comum, casos),
        avaliar_metodo("HPS (IIR comum 80-1200 Hz + Hann)", EstimadorHPS(), pre_comum, casos),
        avaliar_metodo("HPS (IIR largo 80-4000 Hz + Hann)", EstimadorHPS(), pre_largo_hps, casos),
    ]
    return {
        "ambiente": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "plataforma": platform.platform(),
            "semente": semente,
            "taxa_hz": TAXA,
            "janela_amostras": TAMANHO_JANELA,
            "salto_amostras": SALTO,
        },
        "limitacoes": [
            "Sinais sintéticos (tons puros, harmônicos com rolamento espectral e AWGN); "
            "não substituem gravações vocais reais com consoantes e reverberação.",
            "Custo medido é por janela/salto em CPU; não inclui latência física ADC/DAC nem Pygame.",
        ],
        "comparacao_a5": resultados,
        "sustentado_a6_a2_a4": benchmark_sustentado_a2_a4(),
    }


def _imprimir_resumo(relatorio: dict) -> None:
    print("=== A5 — Comparação YIN / ACF / HPS (Global) ===")
    print(f"{'Método':<36} {'Valid%':>7} {'Med(c)':>7} {'P95(c)':>7} "
          f"{'Oit%':>6} {'<=25c%':>7} {'FalsoSil%':>10} {'Med(ms)':>8}")
    for m in relatorio["comparacao_a5"]:
        g = m["global_voiced"]
        s = m["silencio_e_ruido"]
        c = m["custo_por_janela_ms"]
        med_c = f"{g['erro_mediana_cents']:.2f}" if g["erro_mediana_cents"] is not None else "--"
        p95_c = f"{g['erro_p95_cents']:.2f}" if g["erro_p95_cents"] is not None else "--"
        print(f"{m['metodo']:<36} {g['validade_pct']:>7.1f} {med_c:>7} {p95_c:>7} "
              f"{g['erro_oitava_pct']:>6.1f} {g['dentro_25_cents_pct']:>7.1f} "
              f"{s['falsos_pitches_pct']:>10.1f} {c['mediana_ms']:>8.3f}")

    print("\n=== A5 — Detalhe por SNR em vozes harmônicas ===")
    for m in relatorio["comparacao_a5"]:
        linha = [f"{snr}: {m['grupos'][f'voz|snr={snr}']['dentro_25_cents_pct']:.1f}% "
                 f"(oit {m['grupos'][f'voz|snr={snr}']['erro_oitava_pct']:.1f}%)"
                 for snr in ("limpo", "30.0", "20.0", "10.0")]
        print(f"{m['metodo']:<36} " + " | ".join(linha))

    a6 = relatorio["sustentado_a6_a2_a4"]
    print("\n=== A6 — Pipeline A2->A4 sustentado ===")
    print(json.dumps(a6, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experimentos A5/A6 de estimação de pitch")
    parser.add_argument("--semente", type=int, default=SEMENTE_PADRAO)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    relatorio = executar_experimentos(args.semente)
    _imprimir_resumo(relatorio)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(relatorio, indent=2, ensure_ascii=False) + "\n",
                                 encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
