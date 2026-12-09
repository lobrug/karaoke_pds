"""Calibração acústica de latência do microfone via correlação cruzada."""

from __future__ import annotations

import math
import time

import numpy as np

from src.audio_capture import CapturaAudio


def gerar_sinal_calibracao(taxa: int = 16_000, duracao_s: float = 1.4) -> np.ndarray:
    """Gera 3 pulsos espaçados assimetricamente para medição inequívoca de atraso."""
    total = int(round(duracao_s * taxa))
    audio = np.zeros(total, dtype=np.float32)
    tempos_pulso = (0.12, 0.48, 0.96)
    dur_pulso = int(0.065 * taxa)
    tt = np.arange(dur_pulso, dtype=np.float64) / taxa
    win = np.hanning(dur_pulso)
    # Varredura senoidal curta (900 -> 1800 Hz) para picos estreitos de correlação.
    fase = 2.0 * np.pi * (900.0 * tt + 0.5 * (900.0 / (dur_pulso / taxa)) * (tt ** 2))
    pulso = (0.45 * win * np.sin(fase)).astype(np.float32)
    for t0 in tempos_pulso:
        a = int(round(t0 * taxa))
        b = min(total, a + dur_pulso)
        if b > a:
            audio[a:b] = pulso[:b - a]
    return audio


def estimar_atraso_por_correlacao(
    gravado: np.ndarray,
    referencia: np.ndarray,
    t_adc_minus_dac_s: float,
    *,
    taxa: int = 16_000,
    min_delta_s: float = -0.20,
    max_delta_s: float = 0.50,
) -> tuple[float | None, float]:
    """Retorna `(delta_s, correlacao_pico)` pelo pico da correlação cruzada."""
    x = np.asarray(gravado, dtype=np.float64)
    r = np.asarray(referencia, dtype=np.float64)
    if len(x) < len(r) or float(np.sqrt(np.mean(x ** 2))) < 1e-4:
        return None, 0.0

    x = x - np.mean(x)
    r = r - np.mean(r)
    n_fft = 1 << int(math.ceil(math.log2(len(x) + len(r))))
    cc = np.fft.irfft(np.fft.rfft(x, n=n_fft) * np.conj(np.fft.rfft(r, n=n_fft)), n=n_fft)
    norm_r = float(np.linalg.norm(r))
    if norm_r <= 1e-9:
        return None, 0.0
    ener_cum = np.concatenate(([0.0], np.cumsum(x ** 2)))

    lag_min = max(0, int(math.floor((min_delta_s - t_adc_minus_dac_s) * taxa)))
    lag_max = min(len(x) - len(r), int(math.ceil((max_delta_s - t_adc_minus_dac_s) * taxa)))
    if lag_max <= lag_min:
        return None, 0.0

    melhor_lag = lag_min
    melhor_corr = 0.0
    for lag in range(lag_min, lag_max + 1):
        seg_e = math.sqrt(max(0.0, float(ener_cum[lag + len(r)] - ener_cum[lag])))
        if seg_e <= 1e-7:
            continue
        c = float(cc[lag]) / (norm_r * seg_e)
        if c > melhor_corr:
            melhor_corr = c
            melhor_lag = lag

    if melhor_corr < 0.16:
        return None, melhor_corr
    delta_s = t_adc_minus_dac_s + (melhor_lag / taxa)
    return float(max(min_delta_s, min(max_delta_s, delta_s))), melhor_corr


class _TentarNominal(Exception):
    pass


def calibrar_latencia_microfone(config, *, fabrica_captura=None) -> tuple[bool, float | None, str]:
    """Executa pulso acústico curto no hardware e mede a latência residual `delta_s`."""
    taxa = config.taxa
    ref = gerar_sinal_calibracao(taxa=taxa)
    modos = ("hardware", "nominal") if config.modo_relogio == "auto" else (config.modo_relogio,)
    criador = fabrica_captura or (
        lambda c, p, m: CapturaAudio(
            p, c.taxa, c.bloco, c.capacidade_blocos,
            dispositivo=c.dispositivo, tolerancia_relogio_s=c.tolerancia_relogio_s,
            modo_relogio=m, latencia=c.latencia_dispositivo,
        )
    )

    for modo in modos:
        cap = criador(config, ref, modo)
        blocos: list[np.ndarray] = []
        cap.iniciar("calib-" + str(int(time.time() * 1000)))
        try:
            for _ in range(8):
                b = cap.obter_bloco(timeout=1.0)
                blocos.append(b.pcm)
                if b.falha_temporal and modo == "hardware" and "nominal" in modos:
                    raise _TentarNominal()
            cap.iniciar_reproducao()
            t_fim = time.monotonic() + len(ref) / taxa + 1.2
            while time.monotonic() < t_fim:
                b = cap.obter_bloco(timeout=0.5)
                blocos.append(b.pcm)
                if b.falha_temporal and modo == "hardware" and "nominal" in modos:
                    raise _TentarNominal()
                if cap.reproducao_finalizada and len(blocos) * config.bloco >= len(ref) + int(0.6 * taxa):
                    break
            if cap.t_adc_base is None or cap.t_zero_dac is None:
                if modo == "hardware" and "nominal" in modos:
                    continue
                return False, None, "Relógio ADC/DAC indisponível para calibração automática."
            gravado = np.concatenate(blocos) if blocos else np.zeros(0, dtype=np.float32)
            delta_s, corr = estimar_atraso_por_correlacao(
                gravado, ref, cap.t_adc_base - cap.t_zero_dac, taxa=taxa,
            )
            if delta_s is None:
                return False, None, (
                    "Retorno acústico não captado no microfone. Se estiver de fone, ajuste +/- ms manualmente."
                )
            ms = int(round(delta_s * 1000))
            return True, delta_s, f"Calibração automática concluída: {ms:+d} ms (confiança {corr:.2f})."
        except _TentarNominal:
            continue
        except Exception as exc:
            return False, None, f"Falha na calibração: {exc}"
        finally:
            try:
                cap.parar()
            except Exception:
                pass
    return False, None, "Não foi possível completar a calibração de latência."
