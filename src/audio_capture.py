"""Captura e reprodução duplex de áudio via PortAudio (`sounddevice`).

Importar este módulo não abre dispositivos físicos. `CapturaAudio` opera um
stream duplex mono (`16.000 Hz`, blocos de `256` amostras em `float32`) sobre
uma fila SPSC limitada com buffers pré-alocados. O callback transfere amostras
de entrada sem bloqueio, preenche a saída preparada e registra timestamps
ADC/DAC para sincronização temporal.

Suporta dois modos de relógio:
- `hardware`: valida progressão monotônica e coerência dos timestamps ADC/DAC
  reportados pelo PortAudio com tolerância de `1 ms` (backends como Windows MME
  podem reportar `inputBufferAdcTime = 0.0`);
- `nominal`: deriva âncoras temporais pela contagem de amostras e pelas
  latências de entrada/saída informadas pelo stream.

Referências técnicas do PortAudio / `sounddevice`:
- https://portaudio.com/docs/v19-doxydocs/structPaStreamCallbackTimeInfo.html
- https://python-sounddevice.readthedocs.io/en/latest/api/streams.html
"""

from dataclasses import dataclass, replace
import math
from numbers import Integral
from pathlib import Path
from queue import Empty, Full, SimpleQueue
from uuid import uuid4

import numpy as np
import sounddevice as sd


TAXA = 16_000
BLOCO = 256
CAPACIDADE_BLOCOS = 8  # 2.048 amostras (128 ms) na fila SPSC.
TOLERANCIA_RELOGIO_S = 0.001  # Tolerância de deriva ADC/DAC (1 ms).
MODOS_RELOGIO = ("hardware", "nominal")


def _latencias_validas(latencia) -> tuple[float, float]:
    """Normaliza a latência reportada (escalar ou par entrada/saída)."""
    try:
        entrada, saida = latencia
    except TypeError:
        entrada = saida = latencia
    valores = []
    for valor in (entrada, saida):
        try:
            valor = float(valor)
        except (TypeError, ValueError):
            valor = 0.0
        valores.append(valor if math.isfinite(valor) and valor >= 0 else 0.0)
    return valores[0], valores[1]


def _preparar_pcm(acompanhamento) -> np.ndarray:
    pcm = np.asarray([] if acompanhamento is None else acompanhamento, dtype=np.float32)
    if pcm.ndim != 1 or not np.all(np.isfinite(pcm)):
        raise ValueError("O acompanhamento deve ser mono e conter valores finitos.")
    if np.any(np.abs(pcm) > 1):
        raise ValueError("Acompanhamento fora da faixa nominal [-1, 1].")
    # bytes impede alias com o chamador e reativação acidental da escrita.
    return np.frombuffer(pcm.tobytes(), dtype=np.float32)


@dataclass(frozen=True)
class BlocoAudio:
    """Bloco imutável de amostras capturadas e metadados de sincronização."""

    session_id: str
    stream_id: str
    sequencia: int
    indice_inicial: int
    taxa: int
    pcm: np.ndarray  # Imutável quando entregue por obter_bloco.
    adc_bruto_s: float | None
    dac_bruto_s: float | None
    current_s: float | None
    status: str = ""  # Flags PortAudio; não inclui clipping acústico.
    descontinuidade: bool = False  # Integridade das amostras/saída, distinta do relógio.
    clipping: bool = False  # Indício por |PCM| >= 1, não clipping físico comprovado.
    falha_temporal: bool = False  # Retida; não usar este bloco para tempo musical.

    @property
    def quantidade(self) -> int:
        return len(self.pcm)

    @property
    def tempo_relativo_s(self) -> float:
        return self.indice_inicial / self.taxa


class CapturaAudio:
    """Serviço duplex de captura e reprodução com único consumidor.

    Falhas de áudio ou sincronização são retidas fora da fila de blocos para
    invalidação técnica da sessão, sem convertê-las em erro musical do cantor.
    """

    def __init__(self, acompanhamento=None, taxa=TAXA, bloco=BLOCO,
                 capacidade_blocos=CAPACIDADE_BLOCOS, *, dispositivo=None,
                 tolerancia_relogio_s=TOLERANCIA_RELOGIO_S, modo_relogio="hardware",
                 latencia=None):
        if any(isinstance(v, bool) or not isinstance(v, Integral) or v <= 0
               for v in (taxa, bloco, capacidade_blocos)):
            raise ValueError("Taxa, bloco e capacidade precisam ser inteiros positivos.")
        if not math.isfinite(tolerancia_relogio_s) or tolerancia_relogio_s < 0:
            raise ValueError("A tolerância diagnóstica deve ser finita e não negativa.")
        if modo_relogio not in MODOS_RELOGIO:
            raise ValueError(f"modo_relogio deve ser um de {MODOS_RELOGIO}.")
        self._taxa, self._bloco = int(taxa), int(bloco)
        self._capacidade = int(capacidade_blocos)
        self._acompanhamento = _preparar_pcm(acompanhamento)
        self._dispositivo = dispositivo
        self._latencia_solicitada = latencia
        self._tolerancia = float(tolerancia_relogio_s)
        self._modo_relogio = modo_relogio
        self._latencias = (0.0, 0.0)  # Entrada/saída reportadas pelo backend.
        self._stream = None
        self._reiniciar_estado()

    @property
    def modo_relogio(self):
        return self._modo_relogio

    @property
    def latencias_reportadas_s(self):
        """(entrada, saída) usadas no modo nominal; estimativas do backend."""
        return self._latencias

    @property
    def capacidade_blocos(self):
        return self._capacidade

    @property
    def blocos_pendentes(self):
        """Tamanho aproximado da fila (diagnóstico de backlog, sem garantia)."""
        return self._fila.qsize()

    @property
    def taxa(self):
        return self._taxa

    @property
    def bloco(self):
        return self._bloco

    @property
    def acompanhamento(self):
        return self._acompanhamento

    def _reiniciar_estado(self, session_id=None):
        self._fila = SimpleQueue()
        self._livres = SimpleQueue()
        # Mais dois slots em trânsito: callback e cópia no consumidor.
        for _ in range(self._capacidade + 2):
            self._livres.put(np.empty(self.bloco, dtype=np.float32))
        self.session_id = session_id if session_id is not None else str(uuid4())
        self.stream_id = str(uuid4())
        self.amostras = self.blocos = 0
        self.blocos_perdidos = self.amostras_descartadas = 0
        self.primeira_falha = self.erro_callback = self.erro_stream = None
        self._falha_audio = self._falha_temporal = None
        self.status_portaudio = sd.CallbackFlags()  # Acumulado fora da fila.
        self._bases = [None, None]  # ADC, DAC: base fixa do índice zero.
        self._anteriores = [None, None]
        self._coerentes = [None, None]
        self._current_anterior = None
        self._perda_pendente = False
        self._proxima_sequencia = self._proximo_indice = 0
        self._reproducao_solicitada = self._interrupcao_solicitada = False
        self._reproducao_iniciada = self.reproducao_interrompida = False
        self._parando = False
        self.posicao_saida = 0
        self.t_zero_dac_bruto = self.indice_inicio_reproducao = None
        self.informacoes_stream = None

    @property
    def executando(self):
        if self._stream is None:
            return False
        try:
            ativo = self._stream.active
        except Exception as exc:
            self.erro_stream = exc
            raise
        if not ativo and not self._parando:
            self._falhar("stream_encerrado_inesperadamente")
        return ativo

    @property
    def adc_coerente(self):
        return self._coerentes[0]

    @property
    def dac_coerente(self):
        return self._coerentes[1]

    @property
    def t_adc_base(self):
        return self._bases[0] if self.adc_coerente is True and not self.falha_tecnica else None

    @property
    def t_zero_dac(self):
        return self.t_zero_dac_bruto if self.dac_coerente is True and not self.falha_audio else None

    @property
    def reproducao_finalizada(self):
        """Todo PCM enviado à saída; não confirma que já foi ouvido no DAC."""
        return self._reproducao_iniciada and self.posicao_saida == len(self.acompanhamento)

    @property
    def falha_tecnica(self):
        return self.falha_audio or self.falha_sincronizacao

    @property
    def falha_audio(self):
        return (self._falha_audio is not None or self.erro_callback is not None
                or self.erro_stream is not None)

    @property
    def falha_sincronizacao(self):
        return self._falha_temporal is not None

    @property
    def tempo_stream_s(self):
        """Consulta fora do callback, no domínio nominal dos timestamps."""
        try:
            return self._stream.time if self._stream is not None else None
        except Exception as exc:
            self.erro_stream = exc
            raise

    def _falhar(self, motivo, *, temporal=False):
        if temporal:
            if self._falha_temporal is None:
                self._falha_temporal = motivo
        elif self._falha_audio is None:
            self._falha_audio = motivo
        if self.primeira_falha is None:
            self.primeira_falha = motivo

    def iniciar(self, session_id: str | None = None):
        """Abre o stream duplex com saída inicialmente silenciosa."""
        if self._stream is not None:
            raise RuntimeError("Encerre o stream anterior antes de reiniciar.")
        if session_id is not None and (not isinstance(session_id, str)
                                       or not session_id.strip() or session_id == self.session_id):
            raise ValueError("Forneça um ID textual não vazio e novo para a sessão.")
        self._reiniciar_estado(session_id)
        try:
            opcoes = {} if self._latencia_solicitada is None else {"latency": self._latencia_solicitada}
            self._stream = sd.Stream(
                samplerate=self.taxa, blocksize=self.bloco, device=self._dispositivo,
                channels=(1, 1), dtype="float32", callback=self._callback,
                finished_callback=self._stream_finalizado,
                prime_output_buffers_using_stream_callback=False, **opcoes)
            # Abrir o duplex verifica o formato combinado; sem fallback.
            if self._stream.samplerate != self.taxa:
                raise ValueError("O backend não manteve a taxa solicitada.")
            self._latencias = _latencias_validas(self._stream.latency)
            try:
                backends = tuple(sd.query_hostapis(sd.query_devices(d)["hostapi"])["name"]
                                 for d in self._stream.device)
            except Exception:  # Diagnóstico apenas; não impede a sessão.
                backends = None
            self.informacoes_stream = {
                "dispositivos": self._stream.device,
                "backends": backends,
                "latencia_reportada_s": self._stream.latency,
                "portaudio": sd.get_portaudio_version(),
                "modo_relogio": self._modo_relogio,
            }
            self._stream.start()
        except BaseException as exc:
            self.erro_stream = exc
            self.parar()
            raise

    def iniciar_reproducao(self):
        """Solicita amostra zero da mídia no início de um próximo callback."""
        if not self.executando or self.falha_audio:
            raise RuntimeError("É necessário um stream ativo sem falha de áudio retida.")
        if self._reproducao_solicitada or self._interrupcao_solicitada:
            raise RuntimeError("Uma única reprodução por sessão; reinicie para repetir.")
        if not len(self.acompanhamento):
            raise RuntimeError("Nenhum acompanhamento foi preparado.")
        self._reproducao_solicitada = True

    def interromper_reproducao(self):
        """Silêncio nos próximos callbacks; captura continua. Idempotente.

        Não retira amostras já entregues ao backend. Não é pausa/busca.
        """
        self._interrupcao_solicitada = True

    def obter_bloco(self, timeout=0.2) -> BlocoAudio:
        """Um consumidor; espera finita, queue.Empty não representa silêncio."""
        if timeout is None or not math.isfinite(timeout) or timeout < 0:
            raise ValueError("Timeout deve ser finito e não negativo.")
        fila, livres = self._fila, self._livres
        pacote = fila.get(timeout=timeout)
        try:
            pcm = np.frombuffer(pacote.pcm.tobytes(), dtype=np.float32)
        finally:
            livres.put(pacote.pcm)
        if not np.all(np.isfinite(pcm)):
            self._falhar("pcm_nao_finito")
            raise ValueError("Bloco de entrada contém amostras não finitas.")
        lacuna = (pacote.sequencia != self._proxima_sequencia
                  or pacote.indice_inicial != self._proximo_indice)
        self._proxima_sequencia = pacote.sequencia + 1
        self._proximo_indice = pacote.indice_inicial + len(pcm)
        if lacuna:
            self._falhar("sequencia_descontinua")
        return replace(pacote, pcm=pcm,
                       descontinuidade=pacote.descontinuidade or lacuna or self.falha_audio,
                       falha_temporal=pacote.falha_temporal or self.falha_sincronizacao,
                       clipping=bool(np.any(np.abs(pcm) >= 1)))

    def parar(self):
        """Encerra e fecha o stream fora do callback."""
        self._parando = True
        stream = self._stream
        if stream is None:
            return
        try:
            if not stream.stopped:
                stream.stop(ignore_errors=False)
        except BaseException as exc:
            self.erro_stream = exc
            raise
        finally:
            try:
                stream.close(ignore_errors=False)
            except BaseException as exc:
                self.erro_stream = exc
                raise
            finally:
                if stream.closed:
                    self._stream = None

    def _stream_finalizado(self):
        if not self._parando:
            self._falhar("stream_encerrado_inesperadamente")

    def _registrar_relogio(self, canal, valor, indice):
        """Progressão estrita e base fixa; nunca reajustar deriva silenciosamente."""
        if not math.isfinite(valor):
            self._coerentes[canal] = False
            self._falhar("adc_invalido" if canal == 0 else "dac_invalido", temporal=True)
            return None
        base, anterior = self._bases[canal], self._anteriores[canal]
        if indice == 0:
            self._bases[canal] = valor
        elif (base is None or anterior is None or valor <= anterior
              or abs((valor - base) - indice / self.taxa) > self._tolerancia):
            self._coerentes[canal] = False
            self._falhar("adc_incoerente" if canal == 0 else "dac_incoerente", temporal=True)
        elif self._coerentes[canal] is not False:
            self._coerentes[canal] = True
        self._anteriores[canal] = valor
        return valor

    def _callback(self, indata, outdata, frames, time, status):
        # Sem arquivos, logs, PDS, consultas PortAudio ou espera por capacidade.
        outdata.fill(0)
        slot = None
        publicado = False
        try:
            indice, sequencia = self.amostras, self.blocos
            self.amostras += frames
            self.blocos += 1  # Também avançam quando a oferta é perdida.
            self.status_portaudio |= status
            if frames != self.bloco:
                self.blocos_perdidos += 1
                self.amostras_descartadas += frames
                self._perda_pendente = True
                self._falhar("tamanho_bloco_inesperado")
                return  # Não exceder os slots/capacidade em amostras.
            if self._modo_relogio == "nominal":
                # Domínio dos índices de amostra do duplex deslocado pelas
                # latências reportadas: entrada em i/F_s - L_in; saída em j/F_s + L_out.
                relativo = indice / self.taxa
                adc = self._registrar_relogio(0, relativo - self._latencias[0], indice)
                dac = self._registrar_relogio(1, relativo + self._latencias[1], indice)
                current = relativo
            else:
                adc = self._registrar_relogio(0, float(time.inputBufferAdcTime), indice)
                dac = self._registrar_relogio(1, float(time.outputBufferDacTime), indice)
                current = float(time.currentTime)
                if not math.isfinite(current):
                    current = None
                    self._falhar("current_time_invalido", temporal=True)
                elif self._current_anterior is not None and current < self._current_anterior:
                    self._falhar("current_time_regressivo", temporal=True)
            self._current_anterior = current
            flags = str(status) if status else ""
            perda_backend = (status.input_overflow or status.input_underflow
                             or status.output_overflow or status.output_underflow)
            if perda_backend:
                self._falhar(flags)
            try:
                # SPSC: entre esta consulta e put(), só o consumidor remove itens.
                if self._fila.qsize() >= self._capacidade:
                    raise Full
                slot = self._livres.get_nowait()
                np.copyto(slot, indata[:, 0])
                pacote = BlocoAudio(self.session_id, self.stream_id, sequencia, indice,
                                    self.taxa, slot, adc, dac, current, flags,
                                    descontinuidade=self._perda_pendente or bool(perda_backend) or self.falha_audio,
                                    falha_temporal=self.falha_sincronizacao)
                self._fila.put(pacote)
                publicado = True
                slot = None  # Posse transferida ao consumidor.
                self._perda_pendente = False
            except (Empty, Full):
                self.blocos_perdidos += 1
                self.amostras_descartadas += frames
                self._perda_pendente = True
                self._falhar("fila_cheia")

            if self._interrupcao_solicitada:
                self.reproducao_interrompida = not self.reproducao_finalizada
            if (self.falha_audio or self._parando or self._interrupcao_solicitada
                    or not self._reproducao_solicitada or self.reproducao_finalizada):
                return
            n = min(frames, len(self.acompanhamento) - self.posicao_saida)
            outdata[:n, 0] = self.acompanhamento[self.posicao_saida:self.posicao_saida + n]
            if not self._reproducao_iniciada:
                # Amostra zero da mídia, mesmo em silêncio; offset no bloco = 0.
                self.t_zero_dac_bruto = dac
                self.indice_inicio_reproducao = indice
                self._reproducao_iniciada = True
            self.posicao_saida += n
        except Exception as exc:
            outdata.fill(0)  # Inclusive após escrita parcial seguida de exceção.
            if not publicado:
                self.blocos_perdidos += 1
                self.amostras_descartadas += frames
                self._perda_pendente = True
            if self.erro_callback is None:
                self.erro_callback = exc.with_traceback(None)
        finally:
            if slot is not None:
                self._livres.put(slot)


def carregar_wav(caminho: str | Path, taxa=TAXA) -> np.ndarray:
    """Carrega arquivo WAV mono finito na taxa esperada, sem reamostragem."""
    import soundfile as sf

    with sf.SoundFile(caminho) as arquivo:
        if arquivo.format not in ("WAV", "WAVEX", "RF64"):
            raise ValueError("O acompanhamento precisa ser um arquivo WAV.")
        if arquivo.samplerate != taxa or arquivo.channels != 1 or not len(arquivo):
            raise ValueError(f"WAV precisa ser mono, não vazio e ter {taxa} Hz.")
        return _preparar_pcm(arquivo.read(dtype="float32"))
