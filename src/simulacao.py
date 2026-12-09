"""Fontes de áudio simuladas para testes determinísticos e demonstração sem microfone.

`CapturaSimulada` reutiliza integralmente `CapturaAudio`, substituindo apenas o
backend PortAudio por um stream sintético que aciona o mesmo callback com
relógios ADC/DAC coerentes (latências zero). Atende os testes de integração e
os modos `--simular` / `--sem-ui`; não representa latência física real.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import sounddevice as sd

from src.audio_capture import CapturaAudio
from src.contracts import Melody


class VozSintetica:
    """Canto sintético (harmônico) que segue a melodia de referência.

    Parâmetros permitem exercitar desafinação, atraso, transposição de
    oitava, notas omitidas, vibrato e ruído; o gerador é determinístico.
    """

    def __init__(self, melodia: Melody, *, desvio_cents: float = 0.0, atraso_s: float = 0.0,
                 transposicao_semitons: int = 0, notas_omitidas=(), amplitude: float = 0.3,
                 ruido_dbfs: float | None = -70.0, vibrato_cents: float = 0.0,
                 vibrato_hz: float = 5.5, taxa: int = 16_000, semente: int = 0) -> None:
        self.taxa = taxa
        self._inicios = np.array([n.start_s for n in melodia.notes])
        self._fins = np.array([n.end_s for n in melodia.notes])
        fator = 2.0 ** ((desvio_cents / 100.0 + transposicao_semitons) / 12.0)
        self._freqs = np.array([melodia.tuning_a4_hz * 2 ** ((n.midi_note - 69) / 12) * fator
                                for n in melodia.notes])
        self._omitidas = np.zeros(len(melodia.notes), dtype=bool)
        for i in notas_omitidas:
            self._omitidas[i] = True
        self.amplitude = amplitude
        self.atraso_s = atraso_s
        self.vibrato_cents = vibrato_cents
        self.vibrato_hz = vibrato_hz
        self._ruido = 0.0 if ruido_dbfs is None else 10 ** (ruido_dbfs / 20)
        self._rng = np.random.default_rng(semente)
        self._fase = 0.0

    def gerar(self, tempos_musica: np.ndarray | None, quantidade: int) -> np.ndarray:
        ruido = self._ruido * self._rng.standard_normal(quantidade) if self._ruido else np.zeros(quantidade)
        if tempos_musica is None:
            return ruido.astype(np.float32)
        t = np.asarray(tempos_musica, dtype=np.float64) - self.atraso_s
        k = np.searchsorted(self._inicios, t, side="right") - 1
        valido = k >= 0
        kk = np.clip(k, 0, len(self._inicios) - 1)
        ativo = valido & (t < self._fins[kk]) & ~self._omitidas[kk]
        freq = np.where(ativo, self._freqs[kk], 0.0)
        if self.vibrato_cents:
            freq = freq * 2 ** (self.vibrato_cents * np.sin(2 * np.pi * self.vibrato_hz * t) / 1200)
        fase = self._fase + 2 * np.pi * np.cumsum(freq) / self.taxa
        self._fase = float(fase[-1] % (2 * np.pi)) if len(fase) else self._fase
        rampa = 0.01
        env = np.where(ativo, np.minimum(1.0, np.minimum((t - self._inicios[kk]) / rampa,
                                                         (self._fins[kk] - t) / rampa)), 0.0)
        env = np.clip(env, 0.0, 1.0)
        voz = self.amplitude * env * (np.sin(fase) + 0.5 * np.sin(2 * fase) + 0.25 * np.sin(3 * fase)) / 1.75
        return np.clip(voz + ruido, -1.0, 1.0).astype(np.float32)


class StreamSintetico:
    """Imita a interface usada de `sd.Stream`; chama o callback de A1 numa thread.

    tempo_real=True: um bloco a cada H/F_s de relógio de parede.
    tempo_real=False: o mais rápido possível sem nunca exceder a fila de A1
    (simula consumidor sempre pontual; útil para testes determinísticos).
    """

    def __init__(self, captura: "CapturaSimulada", tempo_real: bool, origem_s: float = 100.0) -> None:
        self._captura = captura
        self._tempo_real = tempo_real
        self._origem = origem_s
        self.samplerate = captura.taxa
        self.device = ("simulado", "simulado")
        self.latency = (0.0, 0.0)
        self.active = False
        self.stopped = True
        self.closed = False
        self._amostras = 0
        self._parar = threading.Event()
        self._thread: threading.Thread | None = None
        self.erro: BaseException | None = None

    @property
    def time(self) -> float:
        return self._origem + self._amostras / self.samplerate

    def start(self) -> None:
        self.active, self.stopped = True, False
        self._thread = threading.Thread(target=self._executar, name="stream-sintetico", daemon=True)
        self._thread.start()

    def _executar(self) -> None:
        captura, bloco, taxa = self._captura, self._captura.bloco, self.samplerate
        saida = np.zeros((bloco, 1), dtype=np.float32)
        inicio = time.perf_counter()
        try:
            while not self._parar.is_set():
                if self._tempo_real:
                    espera = inicio + (self._amostras + bloco) / taxa - time.perf_counter()
                    if espera > 0 and self._parar.wait(espera):
                        break
                else:
                    while (captura.blocos_pendentes >= captura.capacidade_blocos - 1
                           and not self._parar.is_set()):
                        time.sleep(0.0005)
                    if self._parar.is_set():
                        break
                entrada = captura.gerar_entrada(self._amostras, bloco)
                ts = self._origem + self._amostras / taxa
                info = SimpleNamespace(inputBufferAdcTime=ts, outputBufferDacTime=ts, currentTime=ts)
                captura._callback(entrada[:, None], saida, bloco, info, sd.CallbackFlags())
                self._amostras += bloco
        except BaseException as exc:  # pragma: no cover - diagnóstico
            self.erro = exc
            self.active = False

    def stop(self, ignore_errors: bool = False) -> None:
        self._parar.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self.active, self.stopped = False, True
        self._captura._stream_finalizado()

    def close(self, ignore_errors: bool = False) -> None:
        if not self.stopped:
            self.stop()
        self.closed, self.active = True, False


class CapturaSimulada(CapturaAudio):
    """A1 com backend sintético; entrada gerada por `voz` (ou silêncio)."""

    def __init__(self, acompanhamento=None, *, voz: VozSintetica | None = None,
                 tempo_real: bool = True, **parametros) -> None:
        super().__init__(acompanhamento, **parametros)
        self._voz = voz
        self._tempo_real = tempo_real

    def iniciar(self, session_id: str | None = None) -> None:
        if self._stream is not None:
            raise RuntimeError("Encerre o stream anterior antes de reiniciar.")
        if session_id is not None and (not isinstance(session_id, str)
                                       or not session_id.strip() or session_id == self.session_id):
            raise ValueError("Forneça um ID textual não vazio e novo para a sessão.")
        self._reiniciar_estado(session_id)
        self._latencias = (0.0, 0.0)
        self._stream = StreamSintetico(self, self._tempo_real)
        self.informacoes_stream = {"dispositivos": self._stream.device, "backends": ("simulado",),
                                   "latencia_reportada_s": self._stream.latency,
                                   "portaudio": None, "modo_relogio": self.modo_relogio}
        self._stream.start()

    def gerar_entrada(self, indice: int, quantidade: int) -> np.ndarray:
        if self._voz is None:
            return np.zeros(quantidade, dtype=np.float32)
        j0 = self.indice_inicio_reproducao
        tempos = None if j0 is None else (np.arange(indice, indice + quantidade) - j0) / self.taxa
        return self._voz.gerar(tempos, quantidade)
