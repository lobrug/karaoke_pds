"""Sinais e objetos de teste; tempos/latências abaixo são exclusivamente simulados."""

from types import SimpleNamespace

import numpy as np
import sounddevice as sd

from src.audio_capture import BlocoAudio
from src.pitch import JanelaAudio


def seno(frequencia=220, quantidade=1024, amplitude=0.4, fase=0):
    return (amplitude * np.sin(2 * np.pi * frequencia * np.arange(quantidade) / 16000 + fase)).astype(np.float32)


def bloco(pcm, indice=0, sequencia=0, session_id="sessao", stream_id="stream", **campos):
    valores = dict(session_id=session_id, stream_id=stream_id, sequencia=sequencia,
                   indice_inicial=indice, taxa=16000, pcm=np.asarray(pcm, dtype=np.float32),
                   adc_bruto_s=10 + indice / 16000, dac_bruto_s=20 + indice / 16000,
                   current_s=15 + indice / 16000)
    valores.update(campos)
    return BlocoAudio(**valores)


def janela(pcm, **campos):
    pcm = np.asarray(pcm, dtype=np.float32)
    energia = float(np.mean(pcm.astype(np.float64) ** 2))
    valores = dict(session_id="sessao", stream_id="stream", sequencia=0,
                   indice_inicial=0, taxa=16000, pcm=pcm, energia=energia,
                   rms=float(np.sqrt(energia)), tempo_centro_relativo_s=(len(pcm) - 1) / 32000)
    valores.update(campos)
    return JanelaAudio(**valores)


def callback(servico, pcm=None, **tempos):
    pcm = np.zeros(servico.bloco, np.float32) if pcm is None else np.asarray(pcm, dtype=np.float32)
    relativo = servico.amostras / servico.taxa
    time = SimpleNamespace(inputBufferAdcTime=tempos.get("adc", 10 + relativo),
                           outputBufferDacTime=tempos.get("dac", 20 + relativo),
                           currentTime=tempos.get("current", 15 + relativo))
    saida = np.full((len(pcm), 1), np.nan, dtype=np.float32)
    servico._callback(pcm[:, None], saida, len(pcm), time, tempos.get("status", sd.CallbackFlags()))
    return saida[:, 0]


class StreamSimulado:
    def __init__(self, **parametros):
        self.parametros = parametros
        self.samplerate = parametros["samplerate"]
        self.device = (0, 1)
        self.latency = (0.01, 0.02)
        self.time = 20.0
        self.active = False
        self.stopped = True
        self.closed = False

    def start(self):
        self.active, self.stopped = True, False

    def stop(self, ignore_errors=False):
        self.active, self.stopped = False, True
        self.parametros["finished_callback"]()

    def close(self, ignore_errors=False):
        self.closed, self.active = True, False
