"""Pré-processamento contínuo, estimação de F0 via YIN e publicação de `PitchFrame`.

Recebe blocos ordenados de `src/audio_capture.py`, aplica filtragem IIR
Butterworth passa-banda contínua em seções de segunda ordem (SOS), forma
janelas sobrepostas, estima a frequência fundamental pelo algoritmo YIN
e projeta os quadros no tempo musical sincronizado pelas âncoras ADC/DAC.
"""

from collections import deque
from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np
from scipy.signal import butter, sosfilt

from src.contracts import PitchFrame, validar_voz as _validar_voz

__all__ = ["PreProcessadorAudio", "JanelaAudio", "EstimadorYIN", "ResultadoYIN",
           "PublicadorPitchFrame", "PitchFrame"]


TAXA = 16_000
TAMANHO_JANELA = 1_024
SALTO = 256
FREQUENCIA_MIN = 80.0
FREQUENCIA_MAX = 1_200.0
ORDEM_FILTRO = 4


def _validar_origem(dados) -> None:
    for nome in ("session_id", "stream_id"):
        valor = getattr(dados, nome)
        if not isinstance(valor, str) or not valor.strip():
            raise ValueError(f"{nome} deve ser texto não vazio.")
    for nome in ("sequencia", "indice_inicial"):
        valor = getattr(dados, nome)
        if isinstance(valor, bool) or not isinstance(valor, Integral) or valor < 0:
            raise ValueError(f"{nome} deve ser inteiro não negativo.")


@dataclass(frozen=True)
class JanelaAudio:
    """Janela filtrada e completa; PCM independente do buffer circular de A2."""

    session_id: str
    stream_id: str
    sequencia: int
    indice_inicial: int
    taxa: int
    pcm: np.ndarray
    energia: float
    rms: float
    tempo_centro_relativo_s: float


class PreProcessadorAudio:
    """Filtro IIR contínuo + janelas sobrepostas; um único consumidor.

    processar_bloco() recebe os BlocoAudio emitidos por CapturaAudio.obter_bloco().
    Primeiro produz zero janelas até acumular 1.024 amostras válidas.
    Uma descontinuidade retém erro e exige reiniciar() em nova sessão.
    """

    def __init__(
        self,
        taxa: int = TAXA,
        tamanho_janela: int = TAMANHO_JANELA,
        salto: int = SALTO,
        frequencia_min: float = FREQUENCIA_MIN,
        frequencia_max: float = FREQUENCIA_MAX,
        ordem_filtro: int = ORDEM_FILTRO,
    ) -> None:
        if any(
            isinstance(x, bool) or not isinstance(x, Integral) or x <= 0
            for x in (taxa, tamanho_janela, salto, ordem_filtro)
        ):
            raise ValueError("Taxa, janela, salto e ordem devem ser inteiros positivos.")
        if salto > tamanho_janela:
            raise ValueError("O salto não pode ultrapassar o tamanho da janela.")
        if not (0 < frequencia_min < frequencia_max < taxa / 2):
            raise ValueError("Faixa do filtro incompatível com a taxa de amostragem.")

        self.taxa = int(taxa)
        self.tamanho_janela = int(tamanho_janela)
        self.salto = int(salto)
        self._sos = butter(
            int(ordem_filtro),
            (frequencia_min, frequencia_max),
            btype="bandpass",
            fs=self.taxa,
            output="sos",
        )
        self.reiniciar()

    def reiniciar(self) -> None:
        """Limpa filtro, histórico, identificação e contadores de uma sessão."""
        self._zi = np.zeros((len(self._sos), 2), dtype=np.float64)
        self._historico = np.empty(self.tamanho_janela, dtype=np.float32)
        self._total = 0
        self._proxima_sequencia = 0
        self._sequencia_janela = 0
        self._session_id = None
        self._stream_id = None
        self._erro = None

    @property
    def erro(self) -> str | None:
        return self._erro

    def _invalidar(self, motivo: str) -> None:
        self._erro = motivo
        raise RuntimeError(f"A2 interrompida: {motivo}. Reinicie em nova sessão.")

    def processar_bloco(self, bloco) -> list[JanelaAudio]:
        """Processa exatamente uma vez o próximo bloco contínuo da A1.

        A estrutura precisa oferecer: session_id, stream_id, sequencia,
        indice_inicial, taxa, pcm, status e descontinuidade.
        """
        if self._erro is not None:
            raise RuntimeError(f"A2 inválida: {self._erro}. Reinicie em nova sessão.")
        try:
            return self._processar_bloco(bloco)
        except Exception as exc:
            # Inclusive erro interno após alteração parcial de filtro/histórico.
            if self._erro is None:
                self._erro = str(exc) or type(exc).__name__
            raise

    def _processar_bloco(self, bloco) -> list[JanelaAudio]:
        _validar_origem(bloco)
        if isinstance(bloco.taxa, bool) or not isinstance(bloco.taxa, Integral):
            self._invalidar("taxa de amostragem precisa ser inteira")
        session_id = bloco.session_id
        stream_id = bloco.stream_id
        if self._session_id is None:
            if bloco.sequencia != 0 or bloco.indice_inicial != 0:
                self._invalidar("primeiro bloco não inicia na amostra/seq 0")
            self._session_id = session_id
            self._stream_id = stream_id

        if (session_id != self._session_id or stream_id != self._stream_id):
            self._invalidar("blocos de sessões/streams diferentes")
        if bloco.taxa != self.taxa:
            self._invalidar("taxa de amostragem incompatível")
        if bloco.sequencia != self._proxima_sequencia or bloco.indice_inicial != self._total:
            self._invalidar("sequência ou índice de amostras descontínuo")
        if bloco.descontinuidade or bloco.status:
            self._invalidar("A1 sinalizou perda ou falha no bloco")

        pcm = np.asarray(bloco.pcm)
        if pcm.ndim != 1 or pcm.size == 0 or pcm.dtype != np.float32:
            self._invalidar("PCM precisa ser mono float32 não vazio")
        if not np.all(np.isfinite(pcm)):
            self._invalidar("PCM contém valores não finitos")

        # IIR processado continuamente com estado preservado entre blocos.
        filtrado, self._zi = sosfilt(self._sos, pcm.astype(np.float64), zi=self._zi)
        janelas = []
        n = self.tamanho_janela

        # Histórico circular de tamanho fixo, sem adicionar zeros artificiais.
        for valor in filtrado:
            self._historico[self._total % n] = valor
            self._total += 1
            if self._total < n or (self._total - n) % self.salto != 0:
                continue

            posicao = self._total % n
            janela = np.concatenate((self._historico[posicao:], self._historico[:posicao]))
            # Memória independente e não gravável para o próximo estágio (A3).
            janela = np.frombuffer(janela.tobytes(), dtype=np.float32)
            energia = float(np.mean(janela.astype(np.float64) ** 2))
            inicio = self._total - n
            janelas.append(
                JanelaAudio(
                    session_id=self._session_id,
                    stream_id=self._stream_id,
                    sequencia=self._sequencia_janela,
                    indice_inicial=inicio,
                    taxa=self.taxa,
                    pcm=janela,
                    energia=energia,
                    rms=float(np.sqrt(energia)),
                    tempo_centro_relativo_s=(inicio + (n - 1) / 2) / self.taxa,
                )
            )
            self._sequencia_janela += 1

        self._proxima_sequencia += 1
        return janelas


# Estimação da frequência fundamental por YIN.
F0_MIN_HZ = 80.0
F0_MAX_HZ = 1_000.0
LIMIAR_YIN = 0.15
LIMIAR_ENERGIA_DBFS = -45.0


@dataclass(frozen=True)
class ResultadoYIN:
    """Estimativa acústica de uma janela de A2, anterior ao PitchFrame (A4).

    confidence = 1 - mínimo normalizado do YIN no período selecionado.
    É uma medida de periodicidade, não uma probabilidade calibrada de acerto.
    O tempo ainda é relativo às amostras, não ao acompanhamento musical.
    """

    session_id: str
    stream_id: str
    sequencia: int
    indice_inicial: int
    tempo_centro_relativo_s: float
    f0_hz: float | None
    is_voiced: bool
    confidence: float
    motivo: str | None = None

    def __post_init__(self) -> None:
        _validar_origem(self)
        _validar_voz(self.f0_hz, self.is_voiced, self.confidence)
        if self.confidence is None:
            raise ValueError("ResultadoYIN exige confidence numérica.")
        if (not math.isfinite(self.tempo_centro_relativo_s)
                or self.tempo_centro_relativo_s < 0):
            raise ValueError("Tempo relativo da estimativa deve ser finito e não negativo.")


class EstimadorYIN:
    """YIN determinístico para janelas monofônicas filtradas de A2.

    Usa diferença quadrática com mesmo número de pares em todos os atrasos,
    normalização pela média cumulativa, primeiro vale abaixo do limiar e
    interpolação parabólica. Não usa referência musical nem corrige oitavas
    com informações da melodia.
    """

    def __init__(
        self,
        taxa: int = TAXA,
        tamanho_janela: int = TAMANHO_JANELA,
        frequencia_min: float = F0_MIN_HZ,
        frequencia_max: float = F0_MAX_HZ,
        limiar_yin: float = LIMIAR_YIN,
        limiar_energia_dbfs: float = LIMIAR_ENERGIA_DBFS,
    ) -> None:
        if (isinstance(taxa, bool) or not isinstance(taxa, Integral) or taxa <= 0
                or isinstance(tamanho_janela, bool)
                or not isinstance(tamanho_janela, Integral) or tamanho_janela <= 0):
            raise ValueError("Taxa e tamanho de janela devem ser inteiros positivos.")
        parametros = (frequencia_min, frequencia_max, limiar_yin,
                      limiar_energia_dbfs)
        if not all(np.isfinite(valor) for valor in parametros):
            raise ValueError("Os parâmetros do YIN devem ser finitos.")
        if not (0 < frequencia_min < frequencia_max < taxa / 2):
            raise ValueError("Faixa de F0 incompatível com a taxa de amostragem.")
        if not (0 < limiar_yin < 1):
            raise ValueError("O limiar normalizado do YIN deve estar entre 0 e 1.")
        if limiar_energia_dbfs > 0:
            raise ValueError("O limiar de silêncio em dBFS não pode ser positivo.")

        self.taxa = int(taxa)
        self.tamanho_janela = int(tamanho_janela)
        self.frequencia_min = float(frequencia_min)
        self.frequencia_max = float(frequencia_max)
        self.limiar_yin = float(limiar_yin)
        self.limiar_rms = 10.0 ** (float(limiar_energia_dbfs) / 20.0)
        self._atraso_max = int(np.ceil(self.taxa / self.frequencia_min))
        # Reservar uma porção fixa de referência e outra deslocada em cada tau.
        # Assim todas as diferenças têm a mesma quantidade de pares.
        if self._atraso_max < 2 or 2 * (self._atraso_max + 1) >= self.tamanho_janela:
            raise ValueError("Janela muito curta para a menor frequência requerida.")

    def processar_janela(self, janela: JanelaAudio) -> ResultadoYIN:
        """Retorna uma estimativa por janela completa, inclusive sem voz."""
        if not isinstance(janela, JanelaAudio):
            raise TypeError("A3 exige uma JanelaAudio produzida pela A2.")
        _validar_origem(janela)
        if (isinstance(janela.taxa, bool) or not isinstance(janela.taxa, Integral)
                or janela.taxa != self.taxa or not isinstance(janela.pcm, np.ndarray)
                or janela.pcm.dtype != np.float32
                or janela.pcm.shape != (self.tamanho_janela,)):
            raise ValueError("Taxa ou tamanho de janela incompatível com A3.")
        if (not np.isfinite(janela.rms) or janela.rms < 0
                or not np.isfinite(janela.energia) or janela.energia < 0):
            raise ValueError("Energia ou RMS inválidos na janela.")
        if not np.all(np.isfinite(janela.pcm)):
            raise ValueError("PCM não finito na janela.")
        sinal = janela.pcm.astype(np.float64)
        energia = float(np.dot(sinal, sinal) / len(sinal))
        if (not math.isclose(janela.energia, energia, rel_tol=1e-6, abs_tol=1e-15)
                or not math.isclose(janela.rms, math.sqrt(energia), rel_tol=1e-6, abs_tol=1e-15)):
            raise ValueError("Energia/RMS não correspondem ao PCM da janela.")
        centro = (janela.indice_inicial + (self.tamanho_janela - 1) / 2) / self.taxa
        if (not math.isfinite(janela.tempo_centro_relativo_s)
                or not math.isclose(janela.tempo_centro_relativo_s, centro, rel_tol=0, abs_tol=1e-9)):
            raise ValueError("Tempo relativo não corresponde aos índices da janela.")

        dados = dict(
            session_id=janela.session_id,
            stream_id=janela.stream_id,
            sequencia=janela.sequencia,
            indice_inicial=janela.indice_inicial,
            tempo_centro_relativo_s=janela.tempo_centro_relativo_s,
        )

        # Gate baseado no RMS filtrado de A2; silêncio não vira uma nota.
        if janela.rms < self.limiar_rms:
            return ResultadoYIN(**dados, f0_hz=None, is_voiced=False,
                                confidence=0.0, motivo="energia_insuficiente")

        sinal = sinal - np.mean(sinal)
        # Um vizinho além da faixa permite distinguir um vale de uma descida
        # ainda em curso em 80 Hz. Sem ele, 75/79 Hz viravam falsos 80 Hz.
        atraso_max = self._atraso_max + 1
        comprimento = self.tamanho_janela - atraso_max

        # d(tau) = sum_j (x[j] - x[j+tau])**2, com j em [0, comprimento).
        # A correlação calculada em C evita um laço Python por amostra.
        referencia = sinal[:comprimento]
        energia_referencia = np.dot(referencia, referencia)
        correlacao = np.correlate(sinal, referencia, mode="valid")
        acumulado = np.empty(self.tamanho_janela + 1, dtype=np.float64)
        acumulado[0] = 0.0
        acumulado[1:] = np.cumsum(sinal * sinal)
        energia_deslocada = (acumulado[comprimento:] - acumulado[:atraso_max + 1])
        diferenca = (energia_referencia + energia_deslocada
                     - 2.0 * correlacao)
        diferenca = np.maximum(diferenca, 0.0)  # Erro de arredondamento.

        # CMND: diferença normalizada pela média acumulada até cada atraso.
        cumulativa = np.cumsum(diferenca[1:])
        normalizada = np.ones(atraso_max + 1, dtype=np.float64)
        normalizada[1:] = np.divide(
            diferenca[1:] * np.arange(1, atraso_max + 1),
            cumulativa,
            out=np.ones(atraso_max, dtype=np.float64),
            where=cumulativa > 1e-20,
        )
        # CMND pode exceder 1; não truncar a função matemática. Passos 4/5:
        # primeiro mínimo local cujo valor interpolado fica sob o limiar.
        atraso = None
        minimo = 1.0
        for candidato in range(2, atraso_max):
            esquerda, centro, direita = normalizada[candidato-1:candidato+2]
            if centro <= esquerda and centro < direita:
                denominador = esquerda - 2 * centro + direita
                deslocamento = 0.5 * (esquerda - direita) / denominador
                minimo = centro - 0.25 * (esquerda - direita) * deslocamento
                if minimo >= self.limiar_yin:
                    continue
                atraso = candidato
                break

        if atraso is None:
            qualidade = float(np.clip(1.0 - np.min(normalizada[2:]), 0.0, 1.0))
            return ResultadoYIN(**dados, f0_hz=None, is_voiced=False,
                                confidence=qualidade, motivo="sem_periodicidade_confiavel")

        qualidade = float(np.clip(1.0 - minimo, 0.0, 1.0))
        periodo = float(atraso)
        # O passo 5 usa d(tau) bruto para o período: interpolar CMND introduz viés.
        # https://www.ee.columbia.edu/~dpwe/e6820/papers/deChevK02-yin.pdf
        esquerda, centro, direita = diferenca[atraso-1:atraso+2]
        denominador = esquerda - 2.0 * centro + direita
        # d(tau) numericamente zero já identifica um período inteiro exato.
        # Uma parábola assimétrica, pela janela finita, deslocaria esse zero
        # e poderia rejeitar um tom de exatamente 80 Hz. O limite abaixo é de
        # arredondamento das somas float64, não um limiar acústico adicional.
        erro_somas = 8 * np.finfo(np.float64).eps * self.tamanho_janela * energia_referencia
        if diferenca[atraso] > erro_somas and denominador > 0:
            deslocamento = 0.5 * (esquerda - direita) / denominador
            if abs(deslocamento) <= 1:
                periodo += float(deslocamento)

        f0 = self.taxa / periodo
        if (not np.isfinite(f0)
                or not self.frequencia_min <= f0 <= self.frequencia_max):
            return ResultadoYIN(**dados, f0_hz=None, is_voiced=False,
                                confidence=qualidade, motivo="fora_da_faixa")

        return ResultadoYIN(**dados, f0_hz=float(f0), is_voiced=True,
                            confidence=qualidade)


# Publicação de PitchFrame no domínio temporal da música.
# As âncoras ADC/DAC verificadas são fornecidas externamente por sessão.


class PublicadorPitchFrame:
    """Pipeline integrado de filtragem/janelamento, YIN e publicação temporal.

    Aceita blocos antes da âncora para aquecer o filtro IIR e o histórico da
    janela sem publicar observações. Após `definir_ancoras()` com `t_adc_base`
    e `t_zero_dac` finitos e coerentes, emite um `PitchFrame` por salto `H`.
    """

    def __init__(
        self,
        pre_processador: PreProcessadorAudio | None = None,
        estimador: EstimadorYIN | None = None,
        *,
        delta_s: float = 0.0,
        tolerancia_relogio_s: float = 0.001,
    ) -> None:
        if not math.isfinite(delta_s):
            raise ValueError("O deslocamento delta_s deve ser finito.")
        if not math.isfinite(tolerancia_relogio_s) or tolerancia_relogio_s < 0:
            raise ValueError("A tolerância diagnóstica deve ser finita e não negativa.")
        self.pre_processador = pre_processador or PreProcessadorAudio()
        self.estimador = estimador or EstimadorYIN()
        if (self.pre_processador.taxa != self.estimador.taxa
                or self.pre_processador.tamanho_janela != self.estimador.tamanho_janela):
            raise ValueError("A2 e A3 precisam usar a mesma taxa e janela.")
        self.delta_s = float(delta_s)
        self._tolerancia_relogio_s = float(tolerancia_relogio_s)
        self.reiniciar()

    def reiniciar(self) -> None:
        """Usar somente após encerrar o consumidor da sessão anterior."""
        self.pre_processador.reiniciar()
        self._session_id = None
        self._stream_id = None
        self._t_adc_base = None
        self._t_zero_dac = None
        self._sequence = 0
        self._ultima_janela = None
        self._ultimo_timestamp = None
        self._historico_visual = deque(maxlen=3)
        self._erro = None

    @property
    def erro(self) -> str | None:
        return self._erro

    @property
    def ancorado(self) -> bool:
        return self._erro is None and self._t_adc_base is not None and self._t_zero_dac is not None

    def definir_ancoras(
        self,
        *,
        session_id: str,
        stream_id: str,
        t_adc_base: float | None,
        t_zero_dac: float | None,
    ) -> None:
        """Recebe âncoras verificadas externamente; não cria fallback de relógio.

        No dispositivo com ADC parado, A1 deve entregar t_adc_base=None.
        A4 rejeita a ausência em vez de converter tempo por contagem de amostras.
        """
        if self._erro is not None:
            raise RuntimeError(f"A4 inválida: {self._erro}.")
        if self.ancorado:
            raise RuntimeError("Âncoras já definidas; reinicie para outra sessão.")
        if (not isinstance(session_id, str) or not session_id.strip()
                or not isinstance(stream_id, str) or not stream_id.strip()):
            raise ValueError("IDs de sessão e stream devem ser textos não vazios.")
        if t_adc_base is None or t_zero_dac is None:
            raise ValueError("ADC e DAC coerentes são obrigatórios; A4 não inventa âncora.")
        if not math.isfinite(t_adc_base) or not math.isfinite(t_zero_dac):
            raise ValueError("Âncoras precisam ser finitas.")
        if ((self._session_id is not None and session_id != self._session_id)
                or (self._stream_id is not None and stream_id != self._stream_id)):
            raise ValueError("Âncoras de sessão ou stream diferentes da captura.")
        self._session_id = session_id
        self._stream_id = stream_id
        self._t_adc_base = float(t_adc_base)
        self._t_zero_dac = float(t_zero_dac)

    def processar_bloco(self, bloco) -> list[PitchFrame]:
        """Recebe um bloco A1; devolve zero ou mais observações para B.

        Antes da âncora, só aquece A2. Em descontinuidade/erro, retém falha
        e interrompe publicação. Não emite ``broken`` como observação musical.
        """
        if self._erro is not None:
            raise RuntimeError(f"A4 inválida: {self._erro}. Reinicie em nova sessão.")
        try:
            if self._session_id is None:
                self._session_id = bloco.session_id
                self._stream_id = bloco.stream_id
            elif bloco.session_id != self._session_id or bloco.stream_id != self._stream_id:
                raise RuntimeError("Bloco pertence a outra sessão ou stream.")
            if getattr(bloco, "falha_temporal", False):
                raise RuntimeError("A1 sinalizou falha temporal; publicação musical bloqueada.")

            janelas = self.pre_processador.processar_bloco(bloco)
            if not self.ancorado:
                return []
            adc = bloco.adc_bruto_s
            if (adc is None or not math.isfinite(adc)
                    or abs((adc - self._t_adc_base) - bloco.indice_inicial / self.pre_processador.taxa)
                    > self._tolerancia_relogio_s):
                raise RuntimeError("Timestamp ADC ausente ou incoerente com a âncora.")

            quadros: list[PitchFrame] = []
            passo_s = self.pre_processador.salto / self.pre_processador.taxa
            for janela in janelas:
                if janela.session_id != self._session_id or janela.stream_id != self._stream_id:
                    raise RuntimeError("Janela pertence a outra sessão ou stream.")
                if (self._ultima_janela is not None
                        and janela.sequencia != self._ultima_janela + 1):
                    raise RuntimeError("Sequência de janelas descontínua.")
                self._ultima_janela = janela.sequencia

                resultado = self.estimador.processar_janela(janela)
                if (resultado.session_id != janela.session_id
                        or resultado.stream_id != janela.stream_id
                        or resultado.sequencia != janela.sequencia
                        or resultado.indice_inicial != janela.indice_inicial):
                    raise RuntimeError("Estimativa YIN não corresponde à janela recebida.")

                # Centro original da janela, não o instante de conclusão do YIN.
                centro_relativo_s = (
                    janela.indice_inicial + (self.pre_processador.tamanho_janela - 1) / 2
                ) / self.pre_processador.taxa
                # Subtrair as âncoras antes de somar o centro preserva precisão
                # relativa mesmo quando a origem absoluta do relógio é grande.
                timestamp_s = ((self._t_adc_base - self._t_zero_dac)
                               + centro_relativo_s - self.delta_s)
                if not math.isfinite(timestamp_s):
                    raise RuntimeError("Timestamp musical inválido.")
                if self._ultimo_timestamp is not None:
                    incremento = timestamp_s - self._ultimo_timestamp
                    if (incremento <= 0 or
                            abs(incremento - passo_s) >= 1.0 / self.pre_processador.taxa):
                        raise RuntimeError("Cadência ou ordem temporal inconsistente.")

                if resultado.is_voiced:
                    f0 = resultado.f0_hz
                    if (f0 is None or not math.isfinite(f0)
                            or not self.estimador.frequencia_min <= f0 <= self.estimador.frequencia_max):
                        raise RuntimeError("YIN sinalizou F0 inválida.")
                    self._historico_visual.append(math.log(f0))
                    display_f0 = (float(math.exp(sorted(self._historico_visual)[1]))
                                  if len(self._historico_visual) == 3 else float(f0))
                else:
                    if resultado.f0_hz is not None:
                        raise RuntimeError("YIN sem voz apresentou uma F0.")
                    self._historico_visual.clear()
                    f0 = None
                    display_f0 = None

                quadros.append(PitchFrame(
                    session_id=self._session_id,
                    sequence=self._sequence,
                    timestamp_s=timestamp_s,
                    f0_hz=f0,
                    is_voiced=resultado.is_voiced,
                    confidence=resultado.confidence,
                    continuity="continuous",
                    display_f0_hz=display_f0,
                ))
                self._sequence += 1
                self._ultimo_timestamp = timestamp_s
            return quadros
        except Exception as exc:
            self._erro = str(exc)
            raise
