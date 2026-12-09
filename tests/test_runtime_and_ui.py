"""Testes C1–C6, relógio nominal (D02), UI Pygame, experimentos A5/A6 e CLI."""

import json
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame

from experiments.compare_pitch import executar_experimentos, main as exp_main
import main as cli_main
from src.audio_capture import CapturaAudio
from src.calibracao import estimar_atraso_por_correlacao, gerar_sinal_calibracao
from src.config import PADRAO, Config
from src.contracts import (GameState, LyricPhrase, LyricToken, Phase,
                           RankingEntry, RequestKind, SummaryKind,
                           TechnicalValidity)
from src.midi_karaoke import (SongEntry, carregar_entrada_musica,
                              carregar_midi_karaoke, listar_musicas,
                              transpor_pcm_wav)
from src.music import (MotorAvaliacao, carregar_melodia, estimar_tom_melodia,
                       formatar_tom, transpor_melodia, validar_duracao_pcm)
from src.ranking import RepositorioRanking, calcular_grade
from src.runtime import Runtime
from src.simulacao import CapturaSimulada, VozSintetica
from src.ui import InterfaceKaraoke
from tests.audio_fixtures import callback, seno


def _melodia_curta():
    return carregar_melodia({
        "schema_version": "0.1",
        "song_id": "curta",
        "title": "Curta",
        "duration_s": 2.4,
        "tuning_a4_hz": 440.0,
        "notes": [
            {"start_s": 0.4, "end_s": 1.1, "midi_note": 60},
            {"start_s": 1.3, "end_s": 2.0, "midi_note": 64},
        ],
    })


class RelogioNominalTests(unittest.TestCase):
    def test_modo_nominal_produz_ancoras_coerentes_com_latencias(self):
        captura = CapturaAudio(np.full(1024, 0.1, np.float32), modo_relogio="nominal")
        captura._latencias = (0.02, 0.03)
        captura.iniciar_reproducao.__func__  # Garante existência do método.
        for i in range(4):
            # Timestamps ADC/DAC do backend propositalmente zerados (como no MME):
            callback(captura, seno(220, 256), adc=0.0, dac=0.0, current=0.0)
            if i == 1:
                captura._reproducao_solicitada = True
            captura.obter_bloco(0)
        self.assertTrue(captura.adc_coerente)
        self.assertTrue(captura.dac_coerente)
        self.assertAlmostEqual(captura.t_adc_base, -0.02)
        self.assertAlmostEqual(captura.t_zero_dac, 2 * 256 / 16000 + 0.03)
        self.assertFalse(captura.falha_tecnica)


class RuntimeTests(unittest.TestCase):
    def _rodar_runtime(self, *, desvio_cents: float = 0.0, notas_omitidas=()):
        melodia = _melodia_curta()
        pcm = np.zeros(int(round(melodia.duration_s * 16_000)), dtype=np.float32)
        self._tmp_rank_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_rank_dir.cleanup)
        cfg = PADRAO.com(contagem_s=0.1, drenagem_max_s=1.0,
                         ranking_path=Path(self._tmp_rank_dir.name) / "ranking.json")
        voz = VozSintetica(melodia, desvio_cents=desvio_cents, notas_omitidas=notas_omitidas)

        def fabrica(c, p, modo):
            return CapturaSimulada(p, voz=voz, tempo_real=False, taxa=c.taxa, bloco=c.bloco,
                                   capacidade_blocos=c.capacidade_blocos, modo_relogio=modo)

        rt = Runtime(cfg, melodia, pcm, fabrica_captura=fabrica, fonte_entrada="teste")
        rt.iniciar()
        return rt

    def test_ciclo_completo_e_retry_limpo(self):
        rt = self._rodar_runtime(desvio_cents=0.0)
        try:
            self.assertEqual(rt.estado().phase, Phase.IDLE)
            rec = rt.solicitar(RequestKind.START, request_id="r1")
            self.assertTrue(rec.accepted)
            # ID repetido é rejeitado imediatamente.
            self.assertFalse(rt.solicitar(RequestKind.START, request_id="r1").accepted)

            fim = rt.aguardar(lambda e: e.phase is Phase.FINISHED, timeout=10.0)
            self.assertEqual(fim.phase, Phase.FINISHED)
            self.assertEqual(fim.technical_validity, TechnicalValidity.VALID)
            self.assertIsNotNone(fim.final_result)
            self.assertEqual(fim.final_result.kind, SummaryKind.COMPLETE)
            self.assertGreater(fim.final_result.official_score, 900.0)
            sid1 = fim.session_id

            # Retry cria sessão nova e zera histórico/combo.
            self.assertTrue(rt.solicitar(RequestKind.RETRY, request_id="r2").accepted)
            fim2 = rt.aguardar(lambda e: e.phase is Phase.FINISHED and e.session_id != sid1, timeout=10.0)
            self.assertEqual(fim2.phase, Phase.FINISHED)
            self.assertNotEqual(fim2.session_id, sid1)
        finally:
            self.assertTrue(rt.encerrar(timeout=5.0))
            self.assertEqual(rt.estado().phase, Phase.CLOSED)

    def test_cancelamento_e_falha_tecnica(self):
        melodia = _melodia_curta()
        pcm = np.zeros(int(round(melodia.duration_s * 16_000)), dtype=np.float32)
        cfg = PADRAO.com(contagem_s=0.1)

        class CapturaQueFalha(CapturaSimulada):
            def gerar_entrada(self, indice: int, quantidade: int) -> np.ndarray:
                if indice > 2560:
                    self._falhar("overflow_simulado")
                return super().gerar_entrada(indice, quantidade)

        rt = Runtime(cfg, melodia, pcm,
                     fabrica_captura=lambda c, p, m: CapturaQueFalha(p, tempo_real=False, modo_relogio=m))
        rt.iniciar()
        try:
            rt.solicitar(RequestKind.START)
            err = rt.aguardar(lambda e: e.phase is Phase.ERROR, timeout=10.0)
            self.assertEqual(err.phase, Phase.ERROR)
            self.assertEqual(err.technical_validity, TechnicalValidity.INVALID)
            self.assertIsNone(err.score)
            self.assertEqual(err.final_result.kind, SummaryKind.INVALID)
            self.assertIsNone(err.final_result.official_score)
        finally:
            rt.encerrar(timeout=5.0)

        # Cancelamento durante tempo real
        rt2 = Runtime(cfg, melodia, pcm,
                      fabrica_captura=lambda c, p, m: CapturaSimulada(p, tempo_real=True, modo_relogio=m))
        rt2.iniciar()
        try:
            rt2.solicitar(RequestKind.START)
            rt2.aguardar(lambda e: e.phase is Phase.RUNNING, timeout=5.0)
            rt2.solicitar(RequestKind.CANCEL)
            canc = rt2.aguardar(lambda e: e.phase is Phase.CANCELLED, timeout=5.0)
            self.assertEqual(canc.phase, Phase.CANCELLED)
            self.assertEqual(canc.final_result.kind, SummaryKind.PARTIAL)
            self.assertIsNone(canc.final_result.official_score)
        finally:
            rt2.encerrar(timeout=5.0)

    def test_fallback_automatico_para_nominal_quando_adc_incoerente(self):
        melodia = _melodia_curta()
        pcm = np.zeros(int(round(melodia.duration_s * 16_000)), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PADRAO.com(contagem_s=0.1, modo_relogio="auto", ranking_path=Path(tmp) / "ranking.json")
            modos = []

            class CapturaHardwareRuim(CapturaSimulada):
                def gerar_entrada(self, indice: int, quantidade: int) -> np.ndarray:
                    if self.modo_relogio == "hardware" and indice >= 256:
                        self._falhar("adc_incoerente", temporal=True)
                    return super().gerar_entrada(indice, quantidade)

            def fabrica(c, p, m):
                modos.append(m)
                return CapturaHardwareRuim(p, voz=VozSintetica(melodia), tempo_real=False, modo_relogio=m)

            rt = Runtime(cfg, melodia, pcm, fabrica_captura=fabrica)
            rt.iniciar()
            try:
                rt.solicitar(RequestKind.START)
                fim = rt.aguardar(lambda e: e.phase is Phase.FINISHED, timeout=10.0)
                self.assertEqual(fim.phase, Phase.FINISHED)
                self.assertEqual(modos, ["hardware", "nominal"])
                self.assertEqual(fim.clock_mode, "nominal")
            finally:
                rt.encerrar(timeout=5.0)


class InterfaceTests(unittest.TestCase):
    def test_ui_nao_importa_runtime_ou_avaliacao_e_desenha_todas_as_fases(self):
        import src.ui as ui_mod
        texto_ui = Path(ui_mod.__file__).read_text(encoding="utf-8")
        for proibido in ("src.runtime", "src.music", "src.pitch", "src.audio_capture", "src.ranking", "src.calibracao"):
            self.assertNotIn(proibido, texto_ui)

        pygame.init()
        try:
            sup = pygame.Surface((960, 600))
            pedidos = []
            melodia = _melodia_curta()
            frases = (
                LyricPhrase(0, 0.4, 1.1, (LyricToken(0.4, 0.7, "Quan"), LyricToken(0.7, 1.1, "do"))),
                LyricPhrase(1, 5.0, 6.0, (LyricToken(5.0, 6.0, "Depois"),)),
            )
            ui = InterfaceKaraoke(lambda: GameState(), lambda k, **kw: pedidos.append((k, kw)))
            from src.contracts import Category, FinalResult, Motivo, NoteResult
            nr = NoteResult(0, Category.PERFEITO, "d04-1.0", 1.0, 1, 0.7, 0.65, 0.05, 1.0, 0.4, 0.0)
            estados = [
                GameState(
                    phase=Phase.IDLE, song_title="Demo", song_duration_s=2.4,
                    reference_notes=melodia.notes, songs=("Demo", "Evidencias"),
                    song_ids=("midi-demo", "midi-evidencias"),
                    song_keys=((0, False), (5, False)),
                    selected_song_index=0, key_shift=2,
                    player_name="Lorenzo",
                    ranking=(
                        RankingEntry("Lorenzo", "midi-demo", "Demo", "medio", 950, 96.5, 12, "SS", "2026-11-28"),
                        RankingEntry("Visitante", "midi-evidencias", "Evidencias", "facil", 820, 88.0, 7, "A", "2026-11-28"),
                    ),
                ),
                GameState(phase=Phase.PREPARING, song_title="Demo", song_duration_s=2.4),
                GameState(phase=Phase.COUNT_IN, count_in_remaining_s=0.6, reference_notes=melodia.notes, lyrics=frases),
                GameState(
                    phase=Phase.RUNNING, song_title="Demo", song_duration_s=2.4, song_time_s=0.8,
                    observation_time_s=0.78, reference_notes=melodia.notes, lyrics=frases,
                    expected_note_index=0, expected_midi_note=60, sung_midi=60.1, nearest_midi_note=60,
                    f0_hz=263.0, display_f0_hz=262.0,
                    pitch_history=((0.5, 261.0), (0.52, None), (0.6, 262.0), (0.78, 262.0)),
                    absolute_error_cents=10.0, error_cents=10.0, score=500.0, accuracy_pct=92.0, combo=1, max_combo=1,
                    feedback=Category.PERFEITO, feedback_note_index=0, note_results=(nr,),
                    technical_validity=TechnicalValidity.VALID,
                    technical_reason=Motivo("clipping", "Aviso de amplitude"),
                ),
                GameState(
                    phase=Phase.FINISHED, songs=("Demo", "Evidencias"), selected_song_index=1,
                    final_result=FinalResult(SummaryKind.COMPLETE, "s1", "d04-1.0", 1000.0, None, 100.0, 1, None, 1, 1, (nr,)),
                ),
                GameState(
                    phase=Phase.CANCELLED,
                    final_result=FinalResult(SummaryKind.PARTIAL, "s1", "d04-1.0", None, 500.0, 100.0, 1, Motivo("cancelado", "Cancelado"), 1, 2, (nr,)),
                ),
                GameState(
                    phase=Phase.ERROR,
                    final_result=FinalResult(SummaryKind.INVALID, "s1", "d04-1.0", None, None, None, 0, Motivo("falha_audio", "Overflow"), 0, 2, ()),
                ),
            ]
            for est in estados:
                ui.desenhar(sup, est)
            ui.processar_evento(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN), estados[0])
            self.assertEqual(pedidos[-1][0], RequestKind.NEXT_SONG)
            ui.processar_evento(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_EQUALS), estados[0])
            self.assertEqual(pedidos[-1][0], RequestKind.SET_KEY_SHIFT)
            self.assertEqual(pedidos[-1][1]["payload"], 3)
            ui.processar_evento(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_MINUS), estados[0])
            self.assertEqual(pedidos[-1][0], RequestKind.SET_KEY_SHIFT)
            self.assertEqual(pedidos[-1][1]["payload"], 1)
            ui.processar_evento(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_g), estados[0])
            self.assertEqual(pedidos[-1][0], RequestKind.TOGGLE_GUIDE)
            ui.processar_evento(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c), estados[0])
            self.assertEqual(pedidos[-1][0], RequestKind.CALIBRATE_LATENCY)
            ui.processar_evento(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n, unicode="n"), estados[0])
            ui.processar_evento(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_BACKSPACE, unicode=""), estados[0])
            for ch in "1":
                ui.processar_evento(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_1, unicode=ch), estados[0])
            ui.processar_evento(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, unicode="\r"), estados[0])
            self.assertEqual(pedidos[-1][0], RequestKind.SET_PLAYER_NAME)
            self.assertEqual(pedidos[-1][1]["payload"], "Lorenz1")
            ui.processar_evento(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE), estados[0])
            self.assertEqual(pedidos[-1][0], RequestKind.START)
            ui.processar_evento(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE), estados[3])
            self.assertEqual(pedidos[-1][0], RequestKind.CANCEL)
            ui.processar_evento(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r), estados[4])
            self.assertEqual(pedidos[-1][0], RequestKind.RETRY)
            self.assertFalse(ui.processar_evento(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE), estados[4]))
            self.assertEqual(pedidos[-1][0], RequestKind.CLOSE)
        finally:
            pygame.quit()

    def test_tema_arcade_e_animacoes_suaves_por_dt(self):
        import src.theme as theme_mod
        texto_tema = Path(theme_mod.__file__).read_text(encoding="utf-8")
        for proibido in ("src.runtime", "src.music", "src.pitch", "src.audio_capture", "src.ranking", "src.calibracao"):
            self.assertNotIn(proibido, texto_tema)

        pygame.init()
        try:
            sup = pygame.Surface((1280, 720))
            relogio = [1.0]
            pedidos = []
            melodia = _melodia_curta()
            ui = InterfaceKaraoke(lambda: GameState(), lambda k, **kw: pedidos.append((k, kw)))
            ui._agora = lambda: relogio[0]
            musicas = tuple(f"Artista {i} - Faixa {i}" for i in range(6))

            # 1. Navegação no seletor interpola destaque/scroll suavemente por dt
            est0 = GameState(phase=Phase.IDLE, songs=musicas, selected_song_index=0, reference_notes=melodia.notes)
            est3 = GameState(phase=Phase.IDLE, songs=musicas, selected_song_index=3, reference_notes=melodia.notes)
            ui.desenhar(sup, est0)
            self.assertAlmostEqual(ui._pos_destaque, 0.0, places=3)
            relogio[0] += 0.03
            ui.desenhar(sup, est3)
            self.assertGreater(ui._pos_destaque, 0.0)
            self.assertLess(ui._pos_destaque, 3.0)
            for _ in range(25):
                relogio[0] += 0.03
                ui.desenhar(sup, est3)
            self.assertAlmostEqual(ui._pos_destaque, 3.0, delta=0.02)

            # 2. Confirmação emite START imediatamente (sem bloquear) e dispara transição visual
            ui.processar_evento(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN), est3)
            self.assertEqual(pedidos[-1][0], RequestKind.START)
            est_run = GameState(phase=Phase.RUNNING, song_title="Faixa 3", song_duration_s=2.4,
                                song_time_s=0.5, reference_notes=melodia.notes, combo=6, max_combo=6)
            relogio[0] += 0.016
            ui.desenhar(sup, est_run)
            self.assertIsNotNone(ui._snapshot)
            relogio[0] += theme_mod.ANIM.transicao_s + 0.05
            ui.desenhar(sup, est_run)
            self.assertIsNone(ui._snapshot)
        finally:
            pygame.quit()

    def test_pista_nao_treme_com_variacao_extrema_de_f0_ou_transicao_count_in(self):
        melodia = _melodia_curta()
        ui = InterfaceKaraoke(lambda: GameState(), lambda *a, **kw: None)
        faixas = []
        for f0 in (None, 82.0, 261.6, 880.0, None, 95.0):
            est = GameState(
                session_id="sessao-estavel",
                phase=Phase.RUNNING,
                reference_notes=melodia.notes,
                display_f0_hz=f0,
            )
            faixas.append(ui._faixa_midi_fixa(est))
        self.assertEqual(len(set(faixas)), 1)

        tempos = [
            ui._tempo_visual_estavel(GameState(session_id="s-mono", phase=Phase.COUNT_IN, count_in_remaining_s=0.5)),
            ui._tempo_visual_estavel(GameState(session_id="s-mono", phase=Phase.COUNT_IN, count_in_remaining_s=0.01)),
            ui._tempo_visual_estavel(GameState(session_id="s-mono", phase=Phase.RUNNING, song_time_s=-0.08)),
            ui._tempo_visual_estavel(GameState(session_id="s-mono", phase=Phase.RUNNING, song_time_s=0.25)),
        ]
        self.assertEqual(tempos, sorted(tempos))

    def test_mapeamento_vertical_bola_e_barra_alinhados(self):
        from src.contracts import ReferenceNote
        from src.music import midi_para_hz
        from src.ui import _hz_para_midi_visual

        # Música aguda (como Evidências: MIDI 65..82).
        notas = (ReferenceNote(0.5, 1.5, 65), ReferenceNote(1.6, 2.5, 77), ReferenceNote(2.6, 3.5, 82))
        est = GameState(session_id="s-y", phase=Phase.RUNNING, reference_notes=notas)
        ui = InterfaceKaraoke(lambda: est, lambda *a, **kw: None)
        area = pygame.Rect(16, 190, 1168, 430)
        plot, lo, _, span = ui._calcular_layout_pista(area, est)

        # Quando canta a nota exata OU uma oitava abaixo, centro da bola == centro Y da barra alvo.
        for nota in notas:
            y_barra = int(round(ui._midi_para_y(nota.midi_note + 0.5, plot, lo, span)))
            for oitava_shift in (0, -12, +12):
                m_cantado = _hz_para_midi_visual(midi_para_hz(nota.midi_note + oitava_shift), 440.0)
                m_vis = ui._alinhar_oitava_visual(m_cantado, float(nota.midi_note))
                y_bola = int(round(ui._midi_para_y(m_vis + 0.5, plot, lo, span)))
                self.assertEqual(y_bola, y_barra)

        # Cantando -2 semitons abaixo e +2 semitons acima da nota alvo: bola desce / sobe proporcionalmente.
        alvo = 77
        y_grave = int(round(ui._midi_para_y(ui._alinhar_oitava_visual(alvo - 2.0, alvo) + 0.5, plot, lo, span)))
        y_alvo = int(round(ui._midi_para_y(alvo + 0.5, plot, lo, span)))
        y_agudo = int(round(ui._midi_para_y(ui._alinhar_oitava_visual(alvo + 2.0, alvo) + 0.5, plot, lo, span)))
        self.assertLess(y_agudo, y_alvo)
        self.assertLess(y_alvo, y_grave)
        self.assertGreater(y_agudo, plot.top + 6)
        self.assertLess(y_grave, plot.bottom - 6)

    def test_trilha_visual_nao_da_spike_de_oitava_em_salto_melodico(self):
        from src.contracts import ReferenceNote
        from src.music import midi_para_hz
        from src.ui import _hz_para_midi_visual

        # Salto tipico de Basket Case (70 -> 77 -> 79) com cantor 2 oitavas abaixo (~46..50).
        notas = (ReferenceNote(0.5, 1.0, 70), ReferenceNote(1.0, 1.4, 77), ReferenceNote(1.4, 1.8, 79))
        hist = tuple((0.5 + i * 0.016, midi_para_hz(45.9 + i * 0.06)) for i in range(60))
        est = GameState(session_id="s-spike", phase=Phase.RUNNING, reference_notes=notas,
                        pitch_history=hist, display_f0_hz=hist[-1][1])
        ui = InterfaceKaraoke(lambda: est, lambda *a, **kw: None)
        desloc = ui._oitava_visual_consistente(est, ui._midi_centro_musica(est))
        self.assertEqual(desloc, 24.0)
        # Curva visual cresce monotonicamente sem nenhum salto de +12/-12 semitons.
        vis = [_hz_para_midi_visual(f0, 440.0) + desloc for _, f0 in hist]
        self.assertTrue(all(vis[k + 1] > vis[k] for k in range(len(vis) - 1)))
        self.assertLess(max(vis[k + 1] - vis[k] for k in range(len(vis) - 1)), 0.2)

        # Filtro antispike dobra rajadas harmonicas longas (+12/+19/+24 st como em Changes).
        serie_com_spike = [56.8] * 6 + [68.8] * 6 + [75.8] * 5 + [56.7] * 6
        limpa = ui._suavizar_spikes_visuais(serie_com_spike)
        self.assertTrue(all(abs(v - 56.8) < 0.25 for v in limpa))

        # Verso grave com refrao agudo (ex.: Evidencias midi_centro=75, verso 69..72, voz 43.7..48.5)
        # deve alinhar em +24 st (encima das barras do verso) e nao em +36 st.
        notas_ev = (
            ReferenceNote(1.0, 1.5, 69),
            ReferenceNote(1.5, 2.0, 70),
            ReferenceNote(2.0, 3.0, 72),
            ReferenceNote(8.0, 9.0, 82),
        )
        hist_ev = tuple((1.0 + i * 0.016, midi_para_hz(43.7 + (i % 10) * 0.35)) for i in range(40))
        est_ev = GameState(session_id="s-ev", phase=Phase.RUNNING, song_time_s=1.64,
                           reference_notes=notas_ev, pitch_history=hist_ev,
                           expected_midi_note=70, display_f0_hz=midi_para_hz(46.0))
        ui_ev = InterfaceKaraoke(lambda: est_ev, lambda *a, **kw: None)
        self.assertEqual(ui_ev._oitava_visual_consistente(est_ev, ui_ev._midi_centro_musica(est_ev), 1.64), 24.0)
        # Se cantar afinado 1 oitava fora da oitava travada (>=8.5 st, erro modular <=2.5 st), encaixa na barra.
        self.assertAlmostEqual(ui_ev._ajustar_oitava_se_afinado(66.2, 79), 78.2, places=2)
        # Em salto perdido (>2.5 st modular), mantem a altura continua sem dar spike.
        self.assertEqual(ui_ev._ajustar_oitava_se_afinado(69.9, 77), 69.9)

        # Corta spike descendente ao parar de falar/cantar (cauda glotica/sub-harmonica),
        # tanto no segmento encerrado quanto no cursor vivo, preservando notas graves sustentadas.
        cauda_fala = [(1.0 + i * 0.016, m) for i, m in enumerate(
            [63.1] * 8 + [62.7, 61.6, 60.7, 59.8, 52.4]
        )]
        suave_cauda = ui._suavizar_spikes_visuais([m for _, m in cauda_fala])
        pts_cauda = list(zip([t for t, _ in cauda_fala], suave_cauda))
        encerrado = ui._cortar_spike_final_segmento(pts_cauda, encerrado=True)
        self.assertTrue(all(abs(m - 63.1) <= 0.35 for _, m in encerrado))
        vivo = ui._cortar_spike_final_segmento(pts_cauda, encerrado=False)
        self.assertAlmostEqual(vivo[-1][1], 63.1, delta=0.35)

        nota_grave_sustentada = [(2.0 + i * 0.016, m) for i, m in enumerate(
            [64.0] * 6 + [60.0] * 6
        )]
        preservado = ui._cortar_spike_final_segmento(nota_grave_sustentada, encerrado=False)
        self.assertAlmostEqual(preservado[-1][1], 60.0, places=2)


class MidiCatalogoTests(unittest.TestCase):
    def test_catalogo_e_todas_as_musicas_midi_carregam_com_letras(self):
        entradas = listar_musicas(Path("assets"))
        nomes = {e.path.name for e in entradas}
        esperados = {
            "melody.json",
            "Beyonce - Halo.mid",
            "Black Sabbath - Changes.kar",
            "Boate Azul.mid",
            "Dire Straits - Sultans of Swing.kar",
            "Evidencias.mid",
            "Green Day - Basket Case.kar",
            "Guns N' Roses - Knockin' on Heaven's Door.kar",
            "Led Zeppelin - Stairway To Heaven.kar",
            "Metallica - Nothing Else Matters.kar",
            "Pink Floyd - Comfortably Numb.kar",
            "Red Hot Chili Peppers - Can't Stop.kar",
            "Rihanna - Umbrella.kar",
        }
        self.assertTrue(esperados.issubset(nomes))
        self.assertNotIn("Pink Floyd - Wish You Were Here.kar", nomes)
        for entrada in entradas:
            if entrada.kind == "midi":
                self.assertIsNotNone(entrada.cover_path, f"Capa ausente para {entrada.path.name}")
                melodia, pcm = carregar_entrada_musica(entrada, PADRAO)
                validar_duracao_pcm(melodia, len(pcm), PADRAO.taxa)
                self.assertGreater(len(melodia.notes), 50)
                self.assertGreater(len(melodia.lyrics), 10)
                if entrada.path.name == "Beyonce - Halo.mid":
                    self.assertTrue(all(48 <= n.midi_note <= 78 for n in melodia.notes))
                MotorAvaliacao(melodia, "t")

    def test_consistencia_melodia_e_letras_catalogo(self):
        # 1. Stairway To Heaven desloca -12st inteiro sem quebrar o clímax em saltos de +-11st
        mel_st, _ = carregar_midi_karaoke(Path("assets/songs/Led Zeppelin - Stairway To Heaven.kar"), usar_cache=True)
        saltos_st = [
            abs(mel_st.notes[i].midi_note - mel_st.notes[i - 1].midi_note)
            for i in range(1, len(mel_st.notes))
            if mel_st.notes[i].start_s - mel_st.notes[i - 1].end_s <= 0.8
        ]
        self.assertLess(max(saltos_st), 10)

        # 2. Nothing Else Matters e Basket Case seguem voz principal em acordes de harmonia
        mel_nem, _ = carregar_midi_karaoke(Path("assets/songs/Metallica - Nothing Else Matters.kar"), usar_cache=True)
        refrao_nem = [n.midi_note for n in mel_nem.notes if 101.0 <= n.start_s <= 104.0]
        self.assertEqual(refrao_nem[:5], [67, 66, 67, 66, 64])  # G4, F#4, G4, F#4, E4

        mel_bc, _ = carregar_midi_karaoke(Path("assets/songs/Green Day - Basket Case.kar"), usar_cache=True)
        self.assertLess(mel_bc.duration_s, 185.0)
        fim_verso_bc = [n.midi_note for n in mel_bc.notes if 8.7 <= n.start_s <= 9.5]
        self.assertEqual(fim_verso_bc, [74, 75, 74])  # D5, D#5, D5 (lead, não F5/G5)

        # 3. Knockin' on Heaven's Door remove notas instrumentais antes da primeira letra
        mel_kn, _ = carregar_midi_karaoke(Path("assets/songs/Guns N' Roses - Knockin' on Heaven's Door.kar"), usar_cache=True)
        self.assertGreater(mel_kn.notes[0].start_s, 34.0)

        # 4. Créditos/metadados removidos das letras (Umbrella e Comfortably Numb)
        mel_umb, _ = carregar_midi_karaoke(Path("assets/songs/Rihanna - Umbrella.kar"), usar_cache=True)
        txt_umb = [" ".join(t.text.strip() for t in f.tokens).lower() for f in mel_umb.lyrics]
        self.assertFalse(any("all rights reserved" in s or "midi by" in s or s == "*******" for s in txt_umb))

        mel_cn, _ = carregar_midi_karaoke(Path("assets/songs/Pink Floyd - Comfortably Numb.kar"), usar_cache=True)
        primeira_cn = "".join(t.text for t in mel_cn.lyrics[0].tokens).strip().lower()
        self.assertNotIn("remix", primeira_cn)
        self.assertIn("hello", primeira_cn)

    def test_modos_de_dificuldade_alteram_tolerancia(self):
        melodia = _melodia_curta()
        pcm = np.zeros(int(round(melodia.duration_s * 16_000)), dtype=np.float32)
        scores = {}
        with tempfile.TemporaryDirectory() as tmp:
            for dif in ("facil", "medio", "dificil"):
                cfg = PADRAO.com(contagem_s=0.1, dificuldade=dif, ranking_path=Path(tmp) / f"{dif}.json")
                voz = VozSintetica(melodia, desvio_cents=60.0)
                rt = Runtime(
                    cfg, melodia, pcm,
                    fabrica_captura=lambda c, p, m, v=voz: CapturaSimulada(p, voz=v, tempo_real=False, modo_relogio=m),
                )
                rt.iniciar()
                try:
                    rt.solicitar(RequestKind.START)
                    fim = rt.aguardar(lambda e: e.phase is Phase.FINISHED, timeout=10.0)
                    scores[dif] = fim.final_result.official_score
                finally:
                    rt.encerrar(timeout=5.0)
        self.assertGreater(scores["facil"], 900.0)   # 60 cents <= 85 -> Perfeito
        self.assertGreater(scores["medio"], 500.0)   # 55 < 60 <= 125 -> Bom
        self.assertLess(scores["medio"], 750.0)
        self.assertEqual(scores["dificil"], 0.0)     # 60 > 50 -> Errou

    def test_runtime_troca_dificuldade_por_pedido(self):
        from src.config import POLITICAS_DIFICULDADE
        melodia = _melodia_curta()
        pcm = np.zeros(int(round(melodia.duration_s * 16_000)), dtype=np.float32)
        rt = Runtime(PADRAO.com(contagem_s=0.1), melodia, pcm,
                     fabrica_captura=lambda c, p, m: CapturaSimulada(p, tempo_real=False, modo_relogio=m))
        rt.iniciar()
        try:
            rt.solicitar(RequestKind.SET_DIFFICULTY, payload=0)
            est = rt.aguardar(lambda e: e.difficulty == "facil", timeout=2.0)
            self.assertEqual(est.difficulty, "facil")
            self.assertEqual(est.perfect_cents, POLITICAS_DIFICULDADE["facil"].perfect_cents)
            self.assertEqual(est.good_cents, POLITICAS_DIFICULDADE["facil"].good_cents)
        finally:
            rt.encerrar(timeout=5.0)

    def test_runtime_troca_musica_no_catalogo(self):
        m1 = _melodia_curta()
        m2 = carregar_melodia({
            "schema_version": "0.1", "song_id": "segunda", "title": "Segunda",
            "duration_s": 2.4, "tuning_a4_hz": 440.0,
            "notes": [{"start_s": 0.4, "end_s": 1.2, "midi_note": 62}],
        })
        pcm = np.zeros(int(round(2.4 * 16_000)), dtype=np.float32)
        bib = [SongEntry("curta", "Curta", Path("a.json"), "json"),
               SongEntry("segunda", "Segunda", Path("b.json"), "json")]
        with tempfile.TemporaryDirectory() as tmp:
            rt = Runtime(
                PADRAO.com(contagem_s=0.1, ranking_path=Path(tmp) / "ranking.json"), m1, pcm, biblioteca=bib,
                carregador_musica=lambda e, c: (m1 if e.song_id == "curta" else m2, pcm),
                fabrica_captura=lambda c, p, m: CapturaSimulada(p, tempo_real=False, modo_relogio=m),
            )
            rt.iniciar()
            try:
                rt.solicitar(RequestKind.NEXT_SONG)
                est = rt.aguardar(lambda e: e.selected_song_index == 1, timeout=2.0)
                self.assertEqual(est.song_title, "Segunda")
                rt.solicitar(RequestKind.START)
                fim = rt.aguardar(lambda e: e.phase is Phase.FINISHED, timeout=10.0)
                self.assertEqual(fim.song_id, "segunda")
            finally:
                rt.encerrar(timeout=5.0)

    def test_ranking_persistencia_e_registro_no_runtime(self):
        self.assertEqual(calcular_grade(980.0), "SS")
        self.assertEqual(calcular_grade(910.0), "S")
        self.assertEqual(calcular_grade(780.0), "A")
        self.assertEqual(calcular_grade(600.0), "B")
        self.assertEqual(calcular_grade(320.0), "C")

        with tempfile.TemporaryDirectory() as tmp:
            rank_path = Path(tmp) / "ranking.json"
            repo = RepositorioRanking(rank_path)
            repo.registrar(
                player_name="Ana", song_id="curta", song_title="Curta",
                difficulty="medio", score=800.0, accuracy_pct=88.0, max_combo=4,
            )
            pos = repo.registrar(
                player_name="Beto", song_id="curta", song_title="Curta",
                difficulty="dificil", score=960.0, accuracy_pct=97.5, max_combo=9,
            )
            self.assertEqual(pos, 1)
            self.assertEqual([e.player_name for e in repo.listar("curta")], ["Beto", "Ana"])

            melodia = _melodia_curta()
            pcm = np.zeros(int(round(melodia.duration_s * 16_000)), dtype=np.float32)
            voz = VozSintetica(melodia, desvio_cents=0.0)
            rt = Runtime(
                PADRAO.com(contagem_s=0.1, ranking_path=rank_path, player_name="Visitante"),
                melodia, pcm,
                fabrica_captura=lambda c, p, m: CapturaSimulada(p, voz=voz, tempo_real=False, modo_relogio=m),
            )
            rt.iniciar()
            try:
                rt.solicitar(RequestKind.SET_PLAYER_NAME, payload="Carlos Cantor")
                est = rt.aguardar(lambda e: e.player_name == "Carlos Cantor", timeout=2.0)
                self.assertEqual(est.player_name, "Carlos Cantor")
                rt.solicitar(RequestKind.START)
                fim = rt.aguardar(lambda e: e.phase is Phase.FINISHED, timeout=10.0)
                self.assertIsNotNone(fim.last_rank_position)
                self.assertTrue(any(e.player_name == "Carlos Cantor" for e in fim.ranking))
            finally:
                rt.encerrar(timeout=5.0)

    def test_transposicao_de_tom_nominal_midi_wav_e_runtime(self):
        melodia = _melodia_curta()
        tom_base = estimar_tom_melodia(melodia)
        self.assertIn("Dó", formatar_tom(*tom_base, 0))
        self.assertEqual(formatar_tom(4, True, 0, curto=True), "Em")
        self.assertEqual(formatar_tom(4, True, 2, curto=True), "F#m")
        self.assertEqual(formatar_tom(4, True, 2), "F#m (Fá# m)")

        mel_2 = transpor_melodia(melodia, 2)
        self.assertEqual([n.midi_note for n in mel_2.notes], [n.midi_note + 2 for n in melodia.notes])

        seno_2s = seno(261.63, 32_000)
        seno_shift = transpor_pcm_wav(seno_2s, 3)
        self.assertEqual(len(seno_shift), len(seno_2s))

        kar_orig, _ = carregar_midi_karaoke(Path("assets/songs/Boate Azul.mid"), usar_cache=False, semitons=0)
        kar_up, _ = carregar_midi_karaoke(Path("assets/songs/Boate Azul.mid"), usar_cache=False, semitons=2)
        self.assertEqual(kar_up.notes[0].midi_note, kar_orig.notes[0].midi_note + 2)

        with tempfile.TemporaryDirectory() as tmp:
            rank_path = Path(tmp) / "ranking.json"
            pcm = np.zeros(int(round(melodia.duration_s * 16_000)), dtype=np.float32)
            # Cantor canta exatamente 2 semitons acima da melodia original; com tom +2 (Ré) acerta tudo.
            voz_re = VozSintetica(mel_2, desvio_cents=0.0)
            rt = Runtime(
                PADRAO.com(contagem_s=0.1, dificuldade="dificil", ranking_path=rank_path),
                melodia, pcm,
                fabrica_captura=lambda c, p, m: CapturaSimulada(p, voz=voz_re, tempo_real=False, modo_relogio=m),
            )
            rt.iniciar()
            try:
                rt.solicitar(RequestKind.SET_KEY_SHIFT, payload=2)
                est = rt.aguardar(lambda e: e.key_shift == 2, timeout=2.0)
                self.assertEqual(est.key_shift, 2)
                rt.solicitar(RequestKind.START)
                fim = rt.aguardar(lambda e: e.phase is Phase.FINISHED, timeout=10.0)
                self.assertGreater(fim.final_result.official_score, 950.0)
            finally:
                rt.encerrar(timeout=5.0)

    def test_voz_guia_e_calibracao_latencia(self):
        # 1. Calibracao acustica por correlacao recupera exatamente atraso de +180 ms
        ref = gerar_sinal_calibracao(16_000)
        atraso_amostras = int(round(0.180 * 16_000))
        gravado = np.concatenate([
            np.zeros(2000 + atraso_amostras, dtype=np.float32),
            0.5 * ref,
            np.zeros(2000, dtype=np.float32),
        ])
        t_adc_minus_dac = -2000 / 16_000.0
        delta_est, corr = estimar_atraso_por_correlacao(gravado, ref, t_adc_minus_dac, taxa=16_000)
        self.assertIsNotNone(delta_est)
        self.assertGreater(corr, 0.9)
        self.assertAlmostEqual(delta_est, 0.180, delta=0.005)

        # 2. Voz-guia altera o PCM gerado mantendo exatamente a duracao
        _, pcm_sem = carregar_midi_karaoke(Path("assets/songs/Boate Azul.mid"), usar_cache=False, incluir_guia=False)
        _, pcm_guia = carregar_midi_karaoke(Path("assets/songs/Boate Azul.mid"), usar_cache=False, incluir_guia=True)
        self.assertEqual(len(pcm_sem), len(pcm_guia))
        self.assertGreater(float(np.max(np.abs(pcm_guia - pcm_sem))), 0.01)

        # 3. Runtime alterna voz-guia e aplica latencia manual (SET_LATENCY_MS)
        melodia = _melodia_curta()
        pcm = np.zeros(int(round(melodia.duration_s * 16_000)), dtype=np.float32)
        voz = VozSintetica(melodia, desvio_cents=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            cfg = PADRAO.com(contagem_s=0.1, ranking_path=tmp_p / "ranking.json")
            rt = Runtime(
                cfg, melodia, pcm,
                fabrica_captura=lambda c, p, m: CapturaSimulada(p, voz=voz, tempo_real=False, modo_relogio=m),
            )
            rt.iniciar()
            try:
                rt.solicitar(RequestKind.TOGGLE_GUIDE)
                rt.solicitar(RequestKind.SET_LATENCY_MS, payload=25)
                est = rt.aguardar(lambda e: e.guide_enabled and e.latency_ms == 25, timeout=2.0)
                self.assertTrue(est.guide_enabled)
                self.assertEqual(est.latency_ms, 25)
                rt.solicitar(RequestKind.START)
                fim = rt.aguardar(lambda e: e.phase is Phase.FINISHED, timeout=10.0)
                self.assertEqual(fim.final_result.kind, SummaryKind.COMPLETE)
                self.assertFalse((tmp_p / "aud").exists())
            finally:
                rt.encerrar(timeout=5.0)


class ExperimentosECliTests(unittest.TestCase):
    def test_experimentos_a5_a6_reproduziveis(self):
        rel = executar_experimentos(semente=123)
        self.assertEqual(len(rel["comparacao_a5"]), 4)
        yin = rel["comparacao_a5"][0]
        self.assertGreater(yin["global_voiced"]["dentro_25_cents_pct"], 95.0)
        self.assertEqual(yin["silencio_e_ruido"]["falsos_pitches"], 0)
        self.assertEqual(rel["sustentado_a6_a2_a4"]["violacoes_orcamento_16ms"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            destino = Path(tmp) / "out.json"
            self.assertEqual(exp_main(["--json-out", str(destino)]), 0)
            lido = json.loads(destino.read_text(encoding="utf-8"))
            self.assertIn("comparacao_a5", lido)

    def test_cli_sem_ui(self):
        with tempfile.TemporaryDirectory() as tmp:
            rank_tmp = Path(tmp) / "cli_ranking.json"
            self.assertEqual(cli_main.main(["--sem-ui", "--ranking", str(rank_tmp)]), 0)
            self.assertTrue(rank_tmp.exists())


if __name__ == "__main__":
    unittest.main()
