from contextlib import ExitStack
from pathlib import Path
from queue import Empty
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

import numpy as np
import sounddevice as sd
import soundfile as sf

from src.audio_capture import CapturaAudio, carregar_wav
from tests.audio_fixtures import StreamSimulado, callback, seno


class CapturaTests(unittest.TestCase):
    def setUp(self):
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        self.patches.enter_context(patch("src.audio_capture.sd.Stream", StreamSimulado))
        self.patches.enter_context(patch("src.audio_capture.sd.query_devices", return_value={"hostapi": 0}))
        self.patches.enter_context(patch("src.audio_capture.sd.query_hostapis", return_value={"name": "Simulado"}))
        self.patches.enter_context(patch("src.audio_capture.sd.get_portaudio_version", return_value=(0, "Simulado")))

    def servico(self, *args, **kwargs):
        servico = CapturaAudio(*args, **kwargs)
        servico.iniciar("sessao-teste")
        self.addCleanup(servico.parar)
        return servico

    def test_duplex_configuracao_e_parada_idempotente(self):
        servico = self.servico()
        stream = servico._stream
        self.assertEqual(stream.parametros["samplerate"], 16000)
        self.assertEqual(stream.parametros["blocksize"], 256)
        self.assertEqual(stream.parametros["channels"], (1, 1))
        self.assertEqual(stream.parametros["dtype"], "float32")
        self.assertTrue(servico.executando)
        servico.parar()
        servico.parar()
        self.assertTrue(stream.closed)
        self.assertFalse(servico.executando)
        self.assertFalse(servico.falha_tecnica)

    def test_pcm_independente_de_entrada_e_slots(self):
        servico = self.servico()
        dados = seno(quantidade=256)
        esperado = dados.copy()
        callback(servico, dados)
        dados.fill(0)
        pacote = servico.obter_bloco(0)
        for _ in range(30):
            callback(servico)
            servico.obter_bloco(0)
        np.testing.assert_array_equal(pacote.pcm, esperado)
        with self.assertRaises(ValueError):
            pacote.pcm.setflags(write=True)

    def test_reproducao_sequencia_fim_e_silencio(self):
        dados = np.linspace(-0.5, 0.5, 600, dtype=np.float32)
        servico = self.servico(dados)
        dados.fill(0)
        np.testing.assert_array_equal(callback(servico), 0)
        servico.obter_bloco(0)
        servico.iniciar_reproducao()
        saidas = []
        for _ in range(3):
            saidas.append(callback(servico))
            servico.obter_bloco(0)
        np.testing.assert_array_equal(np.concatenate(saidas)[:600], servico.acompanhamento)
        np.testing.assert_array_equal(saidas[-1][88:], 0)
        self.assertTrue(servico.reproducao_finalizada)
        self.assertEqual(servico.indice_inicio_reproducao, 256)
        self.assertEqual(servico.t_zero_dac, 20.016)
        self.assertTrue(servico.executando)
        np.testing.assert_array_equal(callback(servico), 0)

    def test_interromper_reproducao_mantem_captura(self):
        servico = self.servico(np.full(2048, 0.2, np.float32))
        servico.iniciar_reproducao()
        callback(servico)
        servico.obter_bloco(0)
        servico.interromper_reproducao()
        servico.interromper_reproducao()
        np.testing.assert_array_equal(callback(servico, seno(quantidade=256)), 0)
        self.assertTrue(servico.reproducao_interrompida)
        self.assertEqual(servico.posicao_saida, 256)
        self.assertFalse(servico.reproducao_finalizada)
        self.assertEqual(servico.obter_bloco(0).indice_inicial, 256)
        self.assertTrue(servico.executando)

    def test_reiniciar_limpa_fila_relogios_ancoras_e_contadores(self):
        servico = self.servico(np.full(512, 0.2, np.float32))
        anterior = (servico.session_id, servico.stream_id)
        callback(servico, adc=float("nan"))
        servico.parar()
        servico.iniciar()
        self.assertNotEqual(anterior[0], servico.session_id)
        self.assertNotEqual(anterior[1], servico.stream_id)
        self.assertEqual((servico.amostras, servico.blocos, servico.blocos_perdidos), (0, 0, 0))
        self.assertFalse(servico.falha_tecnica)
        self.assertIsNone(servico.adc_coerente)
        self.assertIsNone(servico.t_zero_dac)
        with self.assertRaises(Empty):
            servico.obter_bloco(0)
        callback(servico)
        self.assertEqual(servico.obter_bloco(0).sequencia, 0)

    def test_fila_cheia_descarta_novo_e_retem_falha(self):
        servico = self.servico(capacidade_blocos=2)
        for _ in range(4):
            callback(servico)
        self.assertEqual(servico._fila.qsize(), 2)
        self.assertEqual((servico.blocos_perdidos, servico.amostras_descartadas), (2, 512))
        self.assertEqual((servico.amostras, servico.blocos), (1024, 4))
        self.assertEqual(servico.obter_bloco(0).sequencia, 0)
        self.assertEqual(servico.obter_bloco(0).sequencia, 1)
        callback(servico)
        pacote = servico.obter_bloco(0)
        self.assertEqual((pacote.sequencia, pacote.indice_inicial), (4, 1024))
        self.assertTrue(pacote.descontinuidade)
        self.assertTrue(servico.falha_tecnica)

    def test_relogios_normais_e_intervalo_entre_inicios(self):
        servico = self.servico()
        self.assertIsNone(servico.adc_coerente)
        blocos = []
        for _ in range(134):
            callback(servico)
            blocos.append(servico.obter_bloco(0))
        self.assertTrue(servico.adc_coerente)
        self.assertTrue(servico.dac_coerente)
        self.assertEqual(servico.t_adc_base, 10)
        self.assertAlmostEqual(blocos[-1].dac_bruto_s - blocos[0].dac_bruto_s, 2.128)
        self.assertAlmostEqual(servico.amostras / servico.taxa, 2.144)
        self.assertFalse(servico.falha_tecnica)

    def test_adc_invalido_bloqueia_score_sem_silenciar_reproducao(self):
        for invalido in (10.0, 9.0, float("nan"), float("inf")):
            with self.subTest(adc=invalido):
                servico = CapturaAudio(np.full(2048, 0.2, np.float32))
                servico.iniciar()
                try:
                    callback(servico)
                    servico.obter_bloco(0)
                    # Também deve ser possível solicitar reprodução após a falha temporal.
                    callback(servico, adc=invalido)
                    pacote = servico.obter_bloco(0)
                    self.assertTrue(servico.falha_tecnica)
                    self.assertFalse(servico.adc_coerente)
                    self.assertIsNone(servico.t_adc_base)
                    self.assertFalse(pacote.descontinuidade)
                    self.assertTrue(pacote.falha_temporal)
                    servico.iniciar_reproducao()
                    np.testing.assert_array_equal(callback(servico), np.float32(0.2))
                    self.assertTrue(servico.executando)
                finally:
                    servico.parar()

    def test_adc_zero_inicial_pode_ser_origem_legitima(self):
        servico = self.servico()
        callback(servico, adc=0)
        servico.obter_bloco(0)
        callback(servico, adc=0.016)
        self.assertTrue(servico.adc_coerente)
        self.assertEqual(servico.t_adc_base, 0)

    def test_adc_parado_em_0016_e_falha_persistente(self):
        servico = self.servico()
        for adc in (0, 0.016, 0.016, 0.048):
            callback(servico, adc=adc)
            servico.obter_bloco(0)
        self.assertFalse(servico.adc_coerente)
        self.assertTrue(servico.falha_tecnica)

    def test_falha_temporal_atualiza_blocos_antigos_ainda_na_fila(self):
        servico = CapturaAudio()
        callback(servico)
        callback(servico, adc=10)
        antigo = servico.obter_bloco(0)
        self.assertEqual(antigo.sequencia, 0)
        self.assertTrue(antigo.falha_temporal)
        self.assertFalse(antigo.descontinuidade)

    def test_desativacao_inesperada_invalida_servico(self):
        servico = self.servico()
        servico._stream.active = False
        self.assertFalse(servico.executando)
        self.assertTrue(servico.falha_audio)
        self.assertTrue(servico.falha_tecnica)

    def test_falha_fechamento_e_retida_e_stream_pode_ser_liberado_depois(self):
        servico = self.servico()
        stream = servico._stream
        with patch.object(stream, "close", side_effect=RuntimeError("fechar")):
            with self.assertRaisesRegex(RuntimeError, "fechar"):
                servico.parar()
        self.assertTrue(servico.falha_tecnica)
        self.assertIs(servico._stream, stream)
        servico.parar()
        self.assertTrue(stream.closed)

    def test_dac_e_current_invalidos(self):
        for campo, valor in (("dac", 19), ("dac", float("nan")), ("dac", 20.05),
                             ("current", 14), ("current", float("inf"))):
            with self.subTest(campo=campo, valor=valor):
                servico = CapturaAudio()
                callback(servico)
                servico.obter_bloco(0)
                callback(servico, **{campo: valor})
                self.assertTrue(servico.falha_tecnica)
                self.assertIsNone(servico.t_zero_dac)

    def test_overflow_underflow_e_flags_retidos_fora_da_fila(self):
        for nome in ("input_overflow", "input_underflow", "output_overflow", "output_underflow"):
            with self.subTest(flag=nome):
                servico = CapturaAudio(capacidade_blocos=1)
                callback(servico)
                status = sd.CallbackFlags()
                setattr(status, nome, True)
                np.testing.assert_array_equal(callback(servico, status=status), 0)
                self.assertTrue(getattr(servico.status_portaudio, nome))
                self.assertTrue(servico.obter_bloco(0).descontinuidade)
                self.assertTrue(servico.falha_tecnica)

    def test_bloco_tamanho_inesperado_nao_excede_slots(self):
        servico = CapturaAudio()
        np.testing.assert_array_equal(callback(servico, np.zeros(300, np.float32)), 0)
        self.assertEqual((servico.blocos_perdidos, servico.amostras_descartadas), (1, 300))
        self.assertTrue(servico.falha_tecnica)
        with self.assertRaises(Empty):
            servico.obter_bloco(0)

    def test_excecao_callback_retem_erro_e_nao_vaza_slot(self):
        servico = CapturaAudio()
        with patch("src.audio_capture.np.copyto", side_effect=ValueError("falha simulada")):
            np.testing.assert_array_equal(callback(servico), 0)
        self.assertIsInstance(servico.erro_callback, ValueError)
        self.assertEqual(servico.blocos_perdidos, 1)
        for _ in range(30):
            callback(servico)
            self.assertTrue(servico.obter_bloco(0).descontinuidade)

    def test_nao_finito_na_entrada_nao_e_entregue_para_pds(self):
        servico = CapturaAudio()
        callback(servico, np.full(256, np.nan, np.float32))
        with self.assertRaises(ValueError):
            servico.obter_bloco(0)
        self.assertTrue(servico.falha_tecnica)

    def test_produtor_consumidor_preservam_pcm_e_ordem(self):
        servico = CapturaAudio(capacidade_blocos=128)
        erros = []
        recebidos = []

        def consumir():
            try:
                for _ in range(100):
                    recebidos.append(servico.obter_bloco(2))
            except Exception as exc:
                erros.append(exc)

        thread = Thread(target=consumir, daemon=True)
        thread.start()
        for i in range(100):
            callback(servico, np.full(256, i / 100, np.float32))
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertFalse(erros)
        self.assertEqual(len(recebidos), 100)
        for i, pacote in enumerate(recebidos):
            self.assertEqual((pacote.sequencia, pacote.indice_inicial), (i, i * 256))
            np.testing.assert_array_equal(pacote.pcm, np.float32(i / 100))
        self.assertFalse(servico.falha_tecnica)

    def test_abertura_inicio_e_encerramento_com_falhas(self):
        with patch("src.audio_capture.sd.Stream", side_effect=RuntimeError("abrir")):
            servico = CapturaAudio()
            with self.assertRaisesRegex(RuntimeError, "abrir"):
                servico.iniciar()
            self.assertTrue(servico.falha_tecnica)
        with patch.object(StreamSimulado, "start", side_effect=RuntimeError("iniciar")):
            servico = CapturaAudio()
            with self.assertRaisesRegex(RuntimeError, "iniciar"):
                servico.iniciar()
            self.assertIsNone(servico._stream)
        servico = self.servico()
        stream = servico._stream
        with patch.object(stream, "stop", side_effect=RuntimeError("parar")):
            with self.assertRaisesRegex(RuntimeError, "parar"):
                servico.parar()
        self.assertTrue(stream.closed)
        self.assertTrue(servico.falha_tecnica)

    def test_controles_invalidos(self):
        for nome in ("taxa", "bloco", "capacidade_blocos"):
            for valor in (0, -1, True, 1.5):
                with self.subTest(nome=nome, valor=valor), self.assertRaises(ValueError):
                    CapturaAudio(**{nome: valor})
        for pcm in ([np.nan], [2], [[0, 0]]):
            with self.assertRaises(ValueError):
                CapturaAudio(pcm)
        servico = CapturaAudio()
        with self.assertRaises(RuntimeError):
            servico.iniciar_reproducao()
        for timeout in (None, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                servico.obter_bloco(timeout)

    def test_wav_formato_taxa_canais_e_amostras(self):
        with TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "audio.wav"
            sinal = seno()
            sf.write(caminho, sinal, 16000, subtype="FLOAT")
            np.testing.assert_array_equal(carregar_wav(caminho), sinal)
            for dados, taxa in ((sinal, 48000), (np.column_stack([sinal, sinal]), 16000),
                                 (np.empty(0, np.float32), 16000), (np.full(256, np.nan), 16000)):
                sf.write(caminho, dados, taxa, subtype="FLOAT")
                with self.assertRaises(ValueError):
                    carregar_wav(caminho)
