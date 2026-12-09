"""Orquestração da sessão: transporte de blocos, thread trabalhadora e publicação.

Contextos de execução:
- callback de áudio: copia blocos para a fila SPSC limitada de `CapturaAudio`
  sem bloqueio e preenche a saída preparada;
- thread trabalhadora (`Runtime._executar`): consome blocos ordenados, executa
  o pipeline de PDS seguido do motor musical e publica `GameState` imutáveis;
- thread principal (interface): lê o último estado publicado e envia pedidos
  de controle por fila limitada separada (com sinal direto para encerramento).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import queue
import threading
import time
from typing import Callable, Sequence
from uuid import uuid4

import numpy as np

from src.audio_capture import CapturaAudio
from src.calibracao import calibrar_latencia_microfone
from src.config import DIFICULDADES, POLITICAS_DIFICULDADE, Config
from src.contracts import (ACTIVE_PHASES, TERMINAL_PHASES, FinalResult, GameState, Melody,
                           Motivo, MusicalSnapshot, Phase, PitchFrame, RequestKind,
                           RequestRecord, SummaryKind, TechnicalValidity)
from src.midi_karaoke import SongEntry, carregar_entrada_musica, misturar_voz_guia, transpor_pcm_wav
from src.music import MotorAvaliacao, estimar_tom_melodia, transpor_melodia
from src.pitch import EstimadorYIN, PreProcessadorAudio, PublicadorPitchFrame
from src.ranking import RepositorioRanking, normalizar_nome_jogador


FabricaCaptura = Callable[[Config, np.ndarray, str], CapturaAudio]


def fabrica_captura_real(config: Config, pcm: np.ndarray, modo_relogio: str) -> CapturaAudio:
    """Abre captura duplex mono via PortAudio no perfil configurado."""
    return CapturaAudio(pcm, config.taxa, config.bloco, config.capacidade_blocos,
                        dispositivo=config.dispositivo,
                        tolerancia_relogio_s=config.tolerancia_relogio_s,
                        modo_relogio=modo_relogio, latencia=config.latencia_dispositivo)


# --------------------------------------------------------------------------
# Instrumentação de desempenho: estimativas em software, não medições físicas.
# --------------------------------------------------------------------------

class Metricas:
    """Distribuições limitadas em memória; thread-safe para leitura/escrita."""

    def __init__(self, capacidade: int = 20_000) -> None:
        self._dados: dict[str, deque] = {}
        self._contadores: dict[str, int] = {}
        self._lock = threading.Lock()
        self._capacidade = capacidade

    def registrar(self, nome: str, valor_ms: float) -> None:
        with self._lock:
            self._dados.setdefault(nome, deque(maxlen=self._capacidade)).append(valor_ms)
            self._contadores[nome] = self._contadores.get(nome, 0) + 1

    def limpar(self) -> None:
        with self._lock:
            self._dados.clear()
            self._contadores.clear()

    def resumo(self) -> dict[str, dict[str, float]]:
        with self._lock:
            copia = {k: np.array(v, dtype=float) for k, v in self._dados.items() if v}
            contagem = dict(self._contadores)
        resultado = {}
        for nome, valores in copia.items():
            resultado[nome] = dict(
                amostras=int(contagem[nome]),
                mediana_ms=float(np.median(valores)),
                p95_ms=float(np.percentile(valores, 95)),
                p99_ms=float(np.percentile(valores, 99)),
                maximo_ms=float(np.max(valores)),
                acima_100_ms=int(np.count_nonzero(valores > 100.0)))
        return resultado


# --------------------------------------------------------------------------
# Sessão
# --------------------------------------------------------------------------

@dataclass
class _Sessao:
    session_id: str
    publicador: PublicadorPitchFrame
    motor: MotorAvaliacao
    modo_relogio: str
    fase: Phase = Phase.PREPARING
    captura: CapturaAudio | None = None
    validade: TechnicalValidity = TechnicalValidity.NOT_STARTED
    motivo: Motivo | None = None
    aviso: Motivo | None = None
    final: FinalResult | None = None
    amostras: int = 0
    amostras_drenagem: int | None = None
    reproducao_solicitada: bool = False
    t_zero_dac: float | None = None
    ultimo_quadro: PitchFrame | None = None
    historico: deque = field(default_factory=deque)
    ref_nominal: tuple[float, float] | None = None
    ultimo_song_time: float | None = None


class Runtime:
    """Ciclo de vida completo; criar um objeto por execução do programa."""

    def __init__(self, config: Config, melodia: Melody, acompanhamento: np.ndarray, *,
                 fabrica_captura: FabricaCaptura | None = None,
                 fonte_entrada: str = "microfone",
                 biblioteca: Sequence[SongEntry] = (),
                 carregador_musica: Callable[[SongEntry, Config], tuple[Melody, np.ndarray]] | None = None,
                 ranking: RepositorioRanking | None = None) -> None:
        self.config = config
        self.melodia = melodia
        self.acompanhamento = acompanhamento
        self._melodia_base = melodia
        self._pcm_base = acompanhamento
        self._tom_base = estimar_tom_melodia(melodia)
        self.fonte_entrada = fonte_entrada
        self._biblioteca = tuple(biblioteca)
        self._carregador = carregador_musica or carregar_entrada_musica
        self._indice_musica = 0
        self._indice_carregado = 0 if self._biblioteca else None
        self._key_shift = int(config.key_shift)
        self._key_shift_carregado = int(config.key_shift)
        self._guide_enabled = bool(config.guide_enabled)
        self._guide_carregado = bool(config.guide_enabled)
        self._delta_s = float(config.delta_s)
        self._calibration_status: str | None = None
        self._dificuldade = config.dificuldade
        self._politica = config.politica
        self._player_name = normalizar_nome_jogador(config.player_name)
        self._ranking = ranking if ranking is not None else RepositorioRanking(config.ranking_path)
        self._ultimo_rank: int | None = None
        self._fabrica = fabrica_captura or fabrica_captura_real
        self._pedidos: queue.Queue = queue.Queue(maxsize=config.capacidade_pedidos)
        self._ids_vistos: set[str] = set()
        self._ids_lock = threading.Lock()
        self._encerrar = threading.Event()
        self._estado_lock = threading.Lock()
        self._revisao = 0
        self._ultimo_pedido: RequestRecord | None = None
        self._sessao: _Sessao | None = None
        self._thread: threading.Thread | None = None
        self.metricas = Metricas()
        titulos = tuple(e.title for e in self._biblioteca) if self._biblioteca else (melodia.title,)
        sids = tuple(e.song_id for e in self._biblioteca) if self._biblioteca else (melodia.song_id,)
        capas = tuple(str(e.cover_path) if e.cover_path else None for e in self._biblioteca) if self._biblioteca else (None,)
        tons = tuple(e.original_key for e in self._biblioteca) if self._biblioteca else (self._tom_base,)
        self._estado = GameState(
            revision=0, phase=Phase.IDLE, song_id=melodia.song_id, song_title=melodia.title,
            song_duration_s=melodia.duration_s, reference_notes=melodia.notes,
            clock_mode=config.modo_relogio, input_source=fonte_entrada,
            lyrics=melodia.lyrics, songs=titulos, song_ids=sids, song_covers=capas, song_keys=tons,
            selected_song_index=self._indice_musica, key_shift=self._key_shift,
            difficulty=self._dificuldade,
            perfect_cents=self._politica.perfect_cents,
            good_cents=self._politica.good_cents,
            player_name=self._player_name,
            ranking=self._ranking.listar(),
            guide_enabled=self._guide_enabled,
            latency_ms=int(round(self._delta_s * 1000)),
            calibration_status=self._calibration_status)

    # ------------------------------------------------------------ API pública
    def iniciar(self) -> None:
        if self._thread is not None:
            raise RuntimeError("Runtime já iniciado.")
        self._thread = threading.Thread(target=self._executar, name="karaoke-trabalhador", daemon=True)
        self._thread.start()

    def estado(self) -> GameState:
        """Último GameState consistente; nunca espera o trabalhador."""
        with self._estado_lock:
            return self._estado

    def solicitar(self, tipo: RequestKind | str, request_id: str | None = None,
                  payload: int | str | None = None) -> RequestRecord:
        """Admissão imediata no transporte; `last_request` confirma o efeito."""
        kind = RequestKind(tipo)
        rid = request_id or uuid4().hex
        with self._ids_lock:
            if rid in self._ids_vistos:
                return RequestRecord(rid, kind, False, Motivo("id_repetido", "ID de pedido já utilizado."))
            self._ids_vistos.add(rid)
        if kind is RequestKind.CLOSE:
            self._encerrar.set()  # Sinal retido fora da fila saturável.
        try:
            self._pedidos.put_nowait((rid, kind, payload))
        except queue.Full:
            if kind is RequestKind.CLOSE:
                return RequestRecord(rid, kind, True)
            return RequestRecord(rid, kind, False, Motivo("fila_pedidos_cheia", "Fila de pedidos cheia."))
        return RequestRecord(rid, kind, True)

    def encerrar(self, timeout: float = 5.0) -> bool:
        """Pede encerramento e aguarda o trabalhador por tempo limitado."""
        self.solicitar(RequestKind.CLOSE)
        if self._thread is not None:
            self._thread.join(timeout)
            return not self._thread.is_alive()
        return True

    def aguardar(self, condicao: Callable[[GameState], bool], timeout: float) -> GameState:
        """Auxiliar para modo sem interface/testes; consulta periódica."""
        limite = time.monotonic() + timeout
        while True:
            estado = self.estado()
            if condicao(estado) or time.monotonic() >= limite:
                return estado
            time.sleep(0.01)

    # ------------------------------------------------------------ trabalhador
    def _executar(self) -> None:
        try:
            while True:
                if self._encerrar.is_set():
                    self._fechar()
                    return
                sessao = self._sessao
                ativa = sessao is not None and sessao.fase in ACTIVE_PHASES
                try:
                    pedido = self._pedidos.get_nowait() if ativa else self._pedidos.get(timeout=0.05)
                except queue.Empty:
                    pedido = None
                if pedido is not None:
                    self._atender(*pedido)
                    continue
                if ativa:
                    self._passo(sessao)
        except BaseException as exc:  # Fronteira do trabalhador.
            sessao = self._sessao
            if sessao is not None and sessao.fase in ACTIVE_PHASES:
                self._falhar(sessao, Motivo("erro_interno", f"{type(exc).__name__}: {exc}"))
            else:
                self._publicar(fase=Phase.ERROR, motivo=Motivo("erro_interno", str(exc) or type(exc).__name__))
            self._fechar()

    def _atender(self, rid: str, kind: RequestKind, payload: int | str | None = None) -> None:
        sessao = self._sessao
        fase = sessao.fase if sessao is not None else Phase.IDLE
        aceito, motivo = True, None
        if kind is RequestKind.START:
            if fase in ACTIVE_PHASES:
                aceito, motivo = False, Motivo("partida_ativa", "Já existe uma partida ativa.")
        elif kind is RequestKind.RETRY:
            if fase not in TERMINAL_PHASES:
                aceito, motivo = False, Motivo("sem_partida_terminada", "Repetir exige partida terminada.")
        elif kind in (RequestKind.PREV_SONG, RequestKind.NEXT_SONG, RequestKind.SELECT_SONG):
            if fase in ACTIVE_PHASES or not self._biblioteca:
                aceito, motivo = False, Motivo("selecao_indisponivel", "Seleção só fora de partida ativa.")
            elif kind is RequestKind.PREV_SONG:
                self._indice_musica = (self._indice_musica - 1) % len(self._biblioteca)
                self._key_shift = 0
                self._sessao = sessao = None
            elif kind is RequestKind.NEXT_SONG:
                self._indice_musica = (self._indice_musica + 1) % len(self._biblioteca)
                self._key_shift = 0
                self._sessao = sessao = None
            elif payload is None or not 0 <= int(payload) < len(self._biblioteca):
                aceito, motivo = False, Motivo("indice_invalido", "Índice de música inválido.")
            else:
                if int(payload) != self._indice_musica:
                    self._key_shift = 0
                self._indice_musica = int(payload)
                self._sessao = sessao = None
        elif kind is RequestKind.SET_KEY_SHIFT:
            if fase in ACTIVE_PHASES:
                aceito, motivo = False, Motivo("partida_ativa", "Tom só pode mudar fora de partida ativa.")
            elif payload is None or isinstance(payload, bool):
                aceito, motivo = False, Motivo("tom_invalido", "Tom selecionado inválido.")
            else:
                try:
                    desloc = int(payload)
                except (TypeError, ValueError):
                    aceito, motivo = False, Motivo("tom_invalido", "Tom selecionado inválido.")
                else:
                    if -6 <= desloc <= 6:
                        self._key_shift = desloc
                    else:
                        aceito, motivo = False, Motivo("tom_invalido", "Tom selecionado fora do intervalo permitido.")
        elif kind is RequestKind.SET_DIFFICULTY:
            if fase in ACTIVE_PHASES:
                aceito, motivo = False, Motivo("partida_ativa", "Dificuldade só pode mudar fora de partida ativa.")
            elif isinstance(payload, int) and 0 <= payload < len(DIFICULDADES):
                self._dificuldade = DIFICULDADES[payload]
                self._politica = POLITICAS_DIFICULDADE[self._dificuldade]
            elif isinstance(payload, str) and payload in POLITICAS_DIFICULDADE:
                self._dificuldade = payload
                self._politica = POLITICAS_DIFICULDADE[payload]
            else:
                aceito, motivo = False, Motivo("dificuldade_invalida", "Dificuldade inválida.")
        elif kind is RequestKind.SET_PLAYER_NAME:
            if fase in ACTIVE_PHASES:
                aceito, motivo = False, Motivo("partida_ativa", "Nome só pode mudar fora de partida ativa.")
            else:
                self._player_name = normalizar_nome_jogador(None if payload is None else str(payload))
        elif kind is RequestKind.TOGGLE_GUIDE:
            if fase in ACTIVE_PHASES:
                aceito, motivo = False, Motivo("partida_ativa", "Voz-guia só muda fora de partida ativa.")
            else:
                self._guide_enabled = not self._guide_enabled
        elif kind is RequestKind.SET_LATENCY_MS:
            if fase in ACTIVE_PHASES:
                aceito, motivo = False, Motivo("partida_ativa", "Latência só muda fora de partida ativa.")
            elif payload is None or isinstance(payload, bool):
                aceito, motivo = False, Motivo("latencia_invalida", "Valor de latência inválido.")
            else:
                try:
                    ms = max(-200, min(500, int(payload)))
                except (TypeError, ValueError):
                    aceito, motivo = False, Motivo("latencia_invalida", "Valor de latência inválido.")
                else:
                    self._delta_s = ms / 1000.0
                    self._calibration_status = f"Latência ajustada manualmente: {ms:+d} ms"
        elif kind is RequestKind.CALIBRATE_LATENCY:
            if fase in ACTIVE_PHASES:
                aceito, motivo = False, Motivo("partida_ativa", "Calibração indisponível durante a partida.")
            else:
                self._calibration_status = "Calibrando áudio com pulsos curtos..."
                self._publicar_sessao(sessao)
                ok, novo_delta, msg = calibrar_latencia_microfone(self.config, fabrica_captura=self._fabrica)
                self._calibration_status = msg
                if ok and novo_delta is not None:
                    self._delta_s = novo_delta
                else:
                    aceito, motivo = False, Motivo("calibracao_sem_retorno", msg)
        elif kind is RequestKind.CANCEL:
            pass  # Idempotente: sem partida ativa, nada a fazer.
        elif kind is RequestKind.CLOSE:
            self._encerrar.set()
        self._ultimo_pedido = RequestRecord(rid, kind, aceito, motivo)
        if aceito and kind in (RequestKind.START, RequestKind.RETRY):
            self._iniciar_sessao()
        elif aceito and kind is RequestKind.CANCEL and fase in ACTIVE_PHASES:
            self._cancelar(sessao)
        else:
            self._publicar_sessao(sessao)

    def _iniciar_sessao(self) -> None:
        cfg = self.config
        self._ultimo_rank = None
        precisa_recarregar = (
            (self._biblioteca and (self._indice_musica != self._indice_carregado
                                   or self._key_shift != self._key_shift_carregado
                                   or self._guide_enabled != self._guide_carregado))
            or (not self._biblioteca and (self._key_shift != self._key_shift_carregado
                                          or self._guide_enabled != self._guide_carregado))
        )
        if precisa_recarregar:
            self._publicar(fase=Phase.PREPARING, motivo=None)
            try:
                if self._biblioteca:
                    entrada = self._biblioteca[self._indice_musica]
                    cfg_uso = cfg.com(key_shift=self._key_shift, guide_enabled=self._guide_enabled)
                    melodia, pcm = self._carregador(entrada, cfg_uso)
                    self._indice_carregado = self._indice_musica
                else:
                    melodia = transpor_melodia(self._melodia_base, self._key_shift,
                                               midi_min=cfg.midi_min, midi_max=cfg.midi_max)
                    pcm = transpor_pcm_wav(self._pcm_base, self._key_shift)
                    if self._guide_enabled:
                        pcm = misturar_voz_guia(pcm, melodia, taxa=cfg.taxa)
            except Exception as exc:
                self._publicar(fase=Phase.ERROR,
                               motivo=Motivo("carregamento_falhou", f"{type(exc).__name__}: {exc}"))
                return
            self.melodia = melodia
            self.acompanhamento = pcm
            self._key_shift_carregado = self._key_shift
            self._guide_carregado = self._guide_enabled

        sid = uuid4().hex
        publicador = PublicadorPitchFrame(
            PreProcessadorAudio(cfg.taxa, cfg.janela, cfg.salto, cfg.filtro_min_hz,
                                cfg.filtro_max_hz, cfg.ordem_filtro),
            EstimadorYIN(cfg.taxa, cfg.janela, cfg.f0_min_hz, cfg.f0_max_hz,
                         cfg.limiar_yin, cfg.limiar_energia_dbfs),
            delta_s=self._delta_s, tolerancia_relogio_s=cfg.tolerancia_relogio_s)
        motor = MotorAvaliacao(self.melodia, sid, self._politica, salto_s=cfg.salto_s)
        modo = "nominal" if cfg.modo_relogio == "nominal" else "hardware"
        sessao = _Sessao(session_id=sid, publicador=publicador, motor=motor, modo_relogio=modo)
        self._sessao = sessao
        self._publicar_sessao(sessao)
        try:
            sessao.captura = self._abrir_captura(sid, modo)
        except Exception as exc:
            self._falhar(sessao, Motivo("dispositivo_indisponivel", f"{type(exc).__name__}: {exc}"))
            return
        sessao.validade = TechnicalValidity.VALID
        sessao.fase = Phase.COUNT_IN
        self._publicar_sessao(sessao)

    def _abrir_captura(self, sid: str, modo: str) -> CapturaAudio:
        captura = self._fabrica(self.config, self.acompanhamento, modo)
        try:
            captura.iniciar(sid)
        except BaseException:
            try:
                captura.parar()
            except Exception:
                pass
            raise
        return captura

    def _trocar_para_nominal(self, sessao: _Sessao) -> None:
        """Alterna para relógio nominal quando timestamps hardware falham antes da mídia."""
        self._parar_captura(sessao)
        sessao.publicador.reiniciar()
        sessao.modo_relogio = "nominal"
        sessao.amostras = 0
        sessao.aviso = Motivo("relogio_nominal",
                              "Timestamps do backend incoerentes; usando relógio nominal (índices + latência reportada).")
        sessao.captura = self._abrir_captura(sessao.session_id, "nominal")

    def _passo(self, sessao: _Sessao) -> None:
        cfg, captura = self.config, sessao.captura
        if self._verificar_saude(sessao):
            return
        captura = sessao.captura
        try:
            bloco = captura.obter_bloco(timeout=0.02)
        except queue.Empty:
            self._publicar_sessao(sessao)
            return
        except Exception as exc:
            self._falhar(sessao, Motivo("bloco_invalido", str(exc)))
            return
        chegada = time.perf_counter()
        pendentes = captura.blocos_pendentes
        if self._verificar_saude(sessao, bloco):
            return
        try:
            quadros = sessao.publicador.processar_bloco(bloco)
        except Exception as exc:
            self._falhar(sessao, Motivo("pds_falhou", str(exc)))
            return
        sessao.amostras += bloco.quantidade
        fim_bloco = bloco.indice_inicial + bloco.quantidade
        sessao.ref_nominal = (fim_bloco / cfg.taxa, chegada)
        if bloco.clipping and sessao.aviso is None:
            sessao.aviso = Motivo("clipping", "Amplitude de entrada atingiu o limite (aviso, D05).")

        if sessao.fase is Phase.COUNT_IN:
            if not sessao.reproducao_solicitada and sessao.amostras >= cfg.contagem_s * cfg.taxa:
                try:
                    captura.iniciar_reproducao()
                except Exception as exc:
                    self._falhar(sessao, Motivo("reproducao_falhou", str(exc)))
                    return
                sessao.reproducao_solicitada = True
            if (sessao.reproducao_solicitada and not sessao.publicador.ancorado
                    and captura.t_zero_dac_bruto is not None):
                if captura.t_adc_base is None or captura.t_zero_dac is None:
                    self._falhar(sessao, Motivo("ancora_indisponivel", "Âncora ADC/DAC incoerente."))
                    return
                try:
                    sessao.publicador.definir_ancoras(
                        session_id=captura.session_id, stream_id=captura.stream_id,
                        t_adc_base=captura.t_adc_base, t_zero_dac=captura.t_zero_dac)
                except Exception as exc:
                    self._falhar(sessao, Motivo("ancora_rejeitada", str(exc)))
                    return
                sessao.t_zero_dac = captura.t_zero_dac
                sessao.fase = Phase.RUNNING

        try:
            for quadro in quadros:
                sessao.motor.alimentar(quadro)
                sessao.ultimo_quadro = quadro
                sessao.historico.append((quadro.timestamp_s, quadro.display_f0_hz))
        except Exception as exc:
            self._falhar(sessao, Motivo("avaliacao_falhou", str(exc)))
            return
        if sessao.ultimo_quadro is not None:
            limite = sessao.ultimo_quadro.timestamp_s - cfg.historico_s
            while sessao.historico and sessao.historico[0][0] < limite:
                sessao.historico.popleft()

        if sessao.fase is Phase.RUNNING and captura.reproducao_finalizada:
            sessao.fase = Phase.DRAINING
            sessao.amostras_drenagem = sessao.amostras
        if sessao.fase is Phase.DRAINING:
            motor = sessao.motor
            if (motor.todas_finalizadas and motor.progresso_s is not None
                    and motor.progresso_s >= self.melodia.duration_s):
                sessao.final = motor.concluir()
                self._parar_captura(sessao)
                sessao.fase = Phase.FINISHED
                if sessao.final.kind is SummaryKind.COMPLETE and sessao.final.official_score is not None:
                    self._ultimo_rank = self._ranking.registrar(
                        player_name=self._player_name,
                        song_id=self.melodia.song_id,
                        song_title=self.melodia.title,
                        difficulty=self._dificuldade,
                        score=sessao.final.official_score,
                        accuracy_pct=sessao.final.accuracy_pct or 0.0,
                        max_combo=sessao.final.max_combo,
                    )
            elif (sessao.amostras - sessao.amostras_drenagem) / cfg.taxa > cfg.drenagem_max_s:
                self._falhar(sessao, Motivo("timeout_drenagem", "Observações finais insuficientes."))
                return

        self._publicar_sessao(sessao)
        publicado = time.perf_counter()
        self.metricas.registrar("processamento_bloco", (publicado - chegada) * 1000)
        if quadros:
            # Centro da última janela → publicação: metade da janela, latência de
            # entrada reportada, fila pendente e processamento (estimativa).
            atraso = ((cfg.janela - 1) / (2 * cfg.taxa) + captura.latencias_reportadas_s[0]
                      + pendentes * cfg.bloco / cfg.taxa + (publicado - chegada))
            self.metricas.registrar("centro_janela_ate_publicacao_estimado", atraso * 1000)

    def _verificar_saude(self, sessao: _Sessao, bloco=None) -> bool:
        """True quando a sessão terminou/trocou de stream neste passo."""
        captura = sessao.captura
        falha_tempo = captura.falha_sincronizacao or (bloco is not None and bloco.falha_temporal)
        if (falha_tempo and not captura.falha_audio and self.config.modo_relogio == "auto"
                and sessao.modo_relogio == "hardware" and sessao.fase is Phase.COUNT_IN
                and not sessao.reproducao_solicitada):
            try:
                self._trocar_para_nominal(sessao)
            except Exception as exc:
                self._falhar(sessao, Motivo("dispositivo_indisponivel", str(exc)))
            return True
        if captura.falha_tecnica or (bloco is not None and bloco.descontinuidade):
            motivo = captura.primeira_falha or "falha_tecnica"
            detalhe = captura.erro_callback or captura.erro_stream
            self._falhar(sessao, Motivo("falha_audio" if captura.falha_audio else "falha_sincronizacao",
                                        f"{motivo}" + (f" ({detalhe})" if detalhe else "")))
            return True
        return False

    def _parar_captura(self, sessao: _Sessao) -> None:
        captura = sessao.captura
        if captura is None:
            return
        try:
            captura.parar()
        except Exception as exc:
            if sessao.motivo is None:
                sessao.motivo = Motivo("parada_falhou", str(exc))

    def _falhar(self, sessao: _Sessao, motivo: Motivo) -> None:
        sessao.validade = TechnicalValidity.INVALID
        sessao.motivo = motivo
        sessao.final = sessao.motor.invalidar(motivo)
        self._parar_captura(sessao)
        sessao.fase = Phase.ERROR
        self._publicar_sessao(sessao)

    def _cancelar(self, sessao: _Sessao) -> None:
        sessao.final = sessao.motor.cancelar()
        self._parar_captura(sessao)
        sessao.fase = Phase.CANCELLED
        self._publicar_sessao(sessao)

    def _fechar(self) -> None:
        sessao = self._sessao
        self._publicar(fase=Phase.CLOSING, base_sessao=sessao)
        if sessao is not None and sessao.fase in ACTIVE_PHASES:
            sessao.final = sessao.motor.cancelar(Motivo("encerrado", "Programa encerrado."))
            self._parar_captura(sessao)
            sessao.fase = Phase.CANCELLED
        elif sessao is not None:
            self._parar_captura(sessao)
        self._publicar(fase=Phase.CLOSED, base_sessao=sessao)

    # -------------------------------------------------------------- publicação
    def _song_time(self, sessao: _Sessao) -> float | None:
        if sessao.t_zero_dac is None or sessao.captura is None or sessao.fase not in ACTIVE_PHASES:
            return sessao.ultimo_song_time
        try:
            if sessao.modo_relogio == "hardware":
                agora = sessao.captura.tempo_stream_s
                valor = None if agora is None else agora - sessao.t_zero_dac
            elif sessao.ref_nominal is not None:
                base, chegada = sessao.ref_nominal
                valor = base + min(time.perf_counter() - chegada, 0.1) - sessao.t_zero_dac
            else:
                valor = None
        except Exception:
            valor = None
        if valor is not None and math.isfinite(valor):
            if sessao.ultimo_song_time is not None:
                valor = max(valor, sessao.ultimo_song_time)  # Apresentação monotônica.
            sessao.ultimo_song_time = valor
        return sessao.ultimo_song_time

    def _publicar_sessao(self, sessao: _Sessao | None) -> None:
        if sessao is None:
            self._publicar(fase=Phase.IDLE)
            return
        self._publicar(fase=sessao.fase, base_sessao=sessao)

    def _publicar(self, *, fase: Phase, base_sessao: _Sessao | None = None,
                  motivo: Motivo | None = None) -> None:
        cfg = self.config
        s = base_sessao
        snap = s.motor.consultar() if s is not None else MusicalSnapshot(score=None)
        quadro = s.ultimo_quadro if s is not None else None
        contagem = None
        if s is not None and s.fase is Phase.COUNT_IN:
            contagem = max(cfg.contagem_s - s.amostras / cfg.taxa, 0.0)
        validade = s.validade if s is not None else TechnicalValidity.NOT_STARTED
        motivo_tecnico = motivo or (s.motivo or s.aviso if s is not None else None)
        invalido = validade is TechnicalValidity.INVALID
        titulos = tuple(e.title for e in self._biblioteca) if self._biblioteca else (self.melodia.title,)
        sids = tuple(e.song_id for e in self._biblioteca) if self._biblioteca else (self.melodia.song_id,)
        capas = tuple(str(e.cover_path) if e.cover_path else None for e in self._biblioteca) if self._biblioteca else (None,)
        tons = tuple(e.original_key for e in self._biblioteca) if self._biblioteca else (self._tom_base,)
        carregada_bate = (not self._biblioteca) or (self._indice_musica == self._indice_carregado)
        titulo_atual = self.melodia.title if carregada_bate else self._biblioteca[self._indice_musica].title
        duracao_atual = self.melodia.duration_s if carregada_bate else None
        notas_ref = self.melodia.notes if carregada_bate else ()
        letras_ref = self.melodia.lyrics if carregada_bate else ()
        with self._estado_lock:
            self._revisao += 1
            self._estado = GameState(
                revision=self._revisao, phase=fase,
                session_id=s.session_id if s is not None else None,
                song_id=self.melodia.song_id if carregada_bate else self._biblioteca[self._indice_musica].song_id,
                song_title=titulo_atual,
                song_duration_s=duracao_atual,
                song_time_s=self._song_time(s) if s is not None else None,
                observation_time_s=quadro.timestamp_s if quadro is not None else None,
                reference_notes=notas_ref,
                expected_note_index=snap.expected_note_index,
                expected_midi_note=snap.expected_midi_note,
                sung_midi=snap.sung_midi, nearest_midi_note=snap.nearest_midi_note,
                f0_hz=quadro.f0_hz if quadro is not None else None,
                display_f0_hz=quadro.display_f0_hz if quadro is not None else None,
                pitch_history=tuple(s.historico) if s is not None else (),
                absolute_error_cents=snap.absolute_error_cents, error_cents=snap.error_cents,
                score=None if invalido else snap.score,
                accuracy_pct=None if invalido else snap.accuracy_pct,
                combo=snap.combo, max_combo=snap.max_combo,
                feedback=snap.feedback, feedback_note_index=snap.feedback_note_index,
                note_results=snap.note_results,
                technical_validity=validade, technical_reason=motivo_tecnico,
                last_request=self._ultimo_pedido,
                final_result=s.final if s is not None else None,
                count_in_remaining_s=contagem,
                published_monotonic_s=time.perf_counter(),
                clock_mode=s.modo_relogio if s is not None else cfg.modo_relogio,
                input_source=self.fonte_entrada,
                lyrics=letras_ref,
                songs=titulos,
                song_ids=sids,
                song_covers=capas,
                song_keys=tons,
                selected_song_index=self._indice_musica,
                key_shift=self._key_shift,
                difficulty=self._dificuldade,
                perfect_cents=self._politica.perfect_cents,
                good_cents=self._politica.good_cents,
                player_name=self._player_name,
                ranking=self._ranking.listar(),
                last_rank_position=self._ultimo_rank,
                guide_enabled=self._guide_enabled,
                latency_ms=int(round(self._delta_s * 1000)),
                calibration_status=self._calibration_status)
