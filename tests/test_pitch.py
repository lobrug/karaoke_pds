from dataclasses import FrozenInstanceError, replace
import math
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import butter, sosfilt

from src.pitch import (EstimadorYIN, PitchFrame, PreProcessadorAudio,
                       PublicadorPitchFrame, ResultadoYIN)
from tests.audio_fixtures import bloco, janela, seno


class PreProcessadorTests(unittest.TestCase):
    def processar(self, sinal, divisoes):
        pds = PreProcessadorAudio()
        janelas = []
        inicio = 0
        for sequencia, tamanho in enumerate(divisoes):
            janelas.extend(pds.processar_bloco(bloco(sinal[inicio:inicio+tamanho], inicio, sequencia)))
            inicio += tamanho
        self.assertEqual(inicio, len(sinal))
        return pds, janelas

    def test_divisoes_preservam_filtro_janelas_e_indices(self):
        sinal = seno(110, 4096) + seno(880, 4096, 0.1)
        _, referencia = self.processar(sinal, [4096])
        for divisoes in ([256] * 16, [1, 1023, 17, 511, 2544], [128] * 32):
            with self.subTest(divisoes=divisoes):
                _, janelas = self.processar(sinal, divisoes)
                self.assertEqual(len(janelas), 13)
                for i, (atual, esperado) in enumerate(zip(janelas, referencia)):
                    np.testing.assert_array_equal(atual.pcm, esperado.pcm)
                    self.assertEqual((atual.sequencia, atual.indice_inicial), (i, i * 256))
                    self.assertAlmostEqual(atual.tempo_centro_relativo_s, (i * 256 + 511.5) / 16000)

    def test_saida_contra_filtragem_continua_independente(self):
        sinal = np.random.default_rng(42).normal(0, 0.2, 4096).astype(np.float32)
        _, janelas = self.processar(sinal, [256] * 16)
        esperado = sosfilt(butter(4, (80, 1200), fs=16000, btype="bandpass", output="sos"),
                           sinal.astype(np.float64)).astype(np.float32)
        for i, atual in enumerate(janelas):
            np.testing.assert_array_equal(atual.pcm, esperado[i*256:i*256+1024])
            energia = np.mean(atual.pcm.astype(np.float64) ** 2)
            self.assertEqual(atual.energia, energia)
            self.assertAlmostEqual(atual.rms ** 2, energia)
            with self.assertRaises(ValueError):
                atual.pcm.setflags(write=True)

    def test_aquecimento_e_silencio(self):
        pds = PreProcessadorAudio()
        for i in range(3):
            self.assertEqual(pds.processar_bloco(bloco(np.zeros(256), i*256, i)), [])
        saida = pds.processar_bloco(bloco(np.zeros(256), 768, 3))
        self.assertEqual(len(saida), 1)
        self.assertEqual((saida[0].energia, saida[0].rms), (0, 0))

    def test_lacunas_duplicacao_status_e_mistura_invalidam(self):
        for campos in ({"sequencia": 2}, {"indice_inicial": 257}, {"sequencia": 0},
                       {"session_id": "outra"}, {"stream_id": "outro"},
                       {"descontinuidade": True}, {"status": "input overflow"}, {"taxa": 48000}):
            with self.subTest(campos=campos):
                pds = PreProcessadorAudio()
                pds.processar_bloco(bloco(np.zeros(256)))
                invalido = replace(bloco(np.zeros(256), 256, 1), **campos)
                with self.assertRaises(RuntimeError):
                    pds.processar_bloco(invalido)
                self.assertIsNotNone(pds.erro)
                with self.assertRaises(RuntimeError):
                    pds.processar_bloco(bloco(np.zeros(256), 256, 1))

    def test_metadados_invalidos_nao_passam_por_igualdade_numerica(self):
        for campos in ({"session_id": ""}, {"stream_id": " "}, {"sequencia": False},
                       {"sequencia": 0.0}, {"indice_inicial": False}, {"taxa": 16000.0}):
            with self.subTest(campos=campos), self.assertRaises((ValueError, RuntimeError)):
                PreProcessadorAudio().processar_bloco(bloco(np.zeros(256), **campos))

    def test_pcm_invalido(self):
        for dados in (np.zeros((2, 2), np.float32), np.zeros(0, np.float32),
                      np.zeros(256, np.float64), np.full(256, np.nan, np.float32)):
            with self.subTest(shape=dados.shape, dtype=dados.dtype), self.assertRaises(RuntimeError):
                PreProcessadorAudio().processar_bloco(replace(bloco(np.zeros(256)), pcm=dados))

    def test_erro_interno_e_retido(self):
        pds = PreProcessadorAudio()
        with patch("src.pitch.sosfilt", side_effect=ValueError("falha simulada")):
            with self.assertRaises(ValueError):
                pds.processar_bloco(bloco(np.zeros(256)))
        self.assertIsNotNone(pds.erro)
        with self.assertRaises(RuntimeError):
            pds.processar_bloco(bloco(np.zeros(256)))

    def test_reiniciar_zera_estado_do_iir_e_historico(self):
        pds, primeiro = self.processar(seno(220, 2048), [256] * 8)
        pds.reiniciar()
        novo = pds.processar_bloco(bloco(seno(220, 2048), session_id="nova", stream_id="novo"))
        self.assertEqual(novo[0].sequencia, 0)
        for atual, anterior in zip(novo, primeiro):
            np.testing.assert_array_equal(atual.pcm, anterior.pcm)

    def test_configuracoes_invalidas(self):
        for argumentos in ({"salto": 1025}, {"taxa": True}, {"ordem_filtro": 0},
                           {"frequencia_min": 1200}, {"frequencia_max": 9000},
                           {"frequencia_min": np.nan}):
            with self.subTest(argumentos=argumentos), self.assertRaises(ValueError):
                PreProcessadorAudio(**argumentos)


def yin_referencia(pcm):
    """Oráculo YIN escalar: soma direta, CMND e parábola de d(tau), sem FFT.

    Implementa as equações 7/8 e o passo 5 do artigo de de Cheveigné/Kawahara.
    Usado somente nos testes; não é outro estimador de pitch.
    """
    sinal = pcm.astype(np.float64) - np.mean(pcm.astype(np.float64))
    limite = 201  # tau de 80 Hz + vizinho para interpolação.
    comprimento = len(sinal) - limite
    d = np.array([sum((sinal[j] - sinal[j+t]) ** 2 for j in range(comprimento))
                  for t in range(limite+1)])
    cmnd = np.ones(limite+1)
    soma = 0.0
    for t in range(1, limite+1):
        soma += d[t]
        if soma > 0:
            cmnd[t] = d[t] * t / soma
    for t in range(2, limite):
        if cmnd[t] <= cmnd[t-1] and cmnd[t] < cmnd[t+1] and cmnd[t] < 0.15:
            denominador = d[t-1] - 2*d[t] + d[t+1]
            periodo = t + (0.5 * (d[t-1] - d[t+1]) / denominador if denominador > 0 else 0)
            return 16000 / periodo
    return None


class YINTests(unittest.TestCase):
    def test_senoides_fases_e_faixa(self):
        estimador = EstimadorYIN()
        for frequencia in (80, 80.5, 81, 110, 220, 440, 880, 995, 1000):
            for fase in (0, 0.7, 2.1):
                with self.subTest(frequencia=frequencia, fase=fase):
                    resultado = estimador.processar_janela(janela(seno(frequencia, fase=fase)))
                    self.assertTrue(resultado.is_voiced)
                    cents = 1200 * math.log2(resultado.f0_hz / frequencia)
                    self.assertLess(abs(cents), 8, f"erro={cents} cents")
                    self.assertGreater(resultado.confidence, 0.95)

    def test_fora_da_faixa_nao_vira_nota_no_limite_80(self):
        for frequencia in (70, 75, 79, 1010, 1100):
            with self.subTest(frequencia=frequencia):
                resultado = EstimadorYIN().processar_janela(janela(seno(frequencia)))
                self.assertFalse(resultado.is_voiced)
                self.assertIsNone(resultado.f0_hz)

    def test_equacoes_diferenca_cmnd_e_interpolacao_contra_oraculo(self):
        for frequencia in (83.7, 220.3, 433.1, 975.1):
            with self.subTest(frequencia=frequencia):
                pcm = seno(frequencia) + seno(2*frequencia, amplitude=0.04)
                esperado = yin_referencia(pcm)
                resultado = EstimadorYIN().processar_janela(janela(pcm))
                self.assertTrue(resultado.is_voiced)
                self.assertAlmostEqual(resultado.f0_hz, esperado, delta=1e-6)

    def test_silencio_baixa_amplitude_dc_e_ruido(self):
        sinais = (np.zeros(1024), seno(220, amplitude=0.0001), np.full(1024, 0.4),
                  np.random.default_rng(42).normal(0, 0.2, 1024))
        for pcm in sinais:
            with self.subTest(rms=np.sqrt(np.mean(pcm**2))):
                resultado = EstimadorYIN().processar_janela(janela(pcm))
                self.assertFalse(resultado.is_voiced)
                self.assertIsNone(resultado.f0_hz)
                self.assertTrue(0 <= resultado.confidence <= 1)

    def test_harmonicos_e_ruido_controlado(self):
        rng = np.random.default_rng(123)
        for frequencia in (110, 220, 440):
            pcm = seno(frequencia, amplitude=0.3) + seno(2*frequencia, amplitude=0.12)
            pcm += seno(3*frequencia, amplitude=0.06)
            pcm += rng.normal(0, 0.005, 1024).astype(np.float32)
            resultado = EstimadorYIN().processar_janela(janela(pcm))
            self.assertTrue(resultado.is_voiced)
            self.assertLess(abs(1200 * math.log2(resultado.f0_hz / frequencia)), 8)

    def test_energia_incoerente_e_rejeitada(self):
        invalida = replace(janela(seno()), energia=1.0, rms=1.0)
        with self.assertRaises(ValueError):
            EstimadorYIN().processar_janela(invalida)

    def test_pcm_e_metadados_invalidos(self):
        base = janela(seno())
        alteracoes = ({"pcm": np.full(1024, np.nan, np.float32)}, {"pcm": seno(quantidade=100)},
                      {"pcm": np.ones(1024, np.complex64)}, {"taxa": 48000}, {"rms": -1},
                      {"energia": np.inf}, {"session_id": ""}, {"stream_id": ""},
                      {"sequencia": False}, {"indice_inicial": -1},
                      {"tempo_centro_relativo_s": np.nan})
        for campos in alteracoes:
            with self.subTest(campos=list(campos)), self.assertRaises((ValueError, TypeError)):
                EstimadorYIN().processar_janela(replace(base, **campos))

    def test_configuracoes_invalidas(self):
        for argumentos in ({"tamanho_janela": 256}, {"taxa": True}, {"frequencia_min": 0},
                           {"frequencia_max": 8000}, {"limiar_yin": 0}, {"limiar_yin": 1},
                           {"limiar_energia_dbfs": 1}, {"limiar_yin": np.nan}):
            with self.subTest(argumentos=argumentos), self.assertRaises(ValueError):
                EstimadorYIN(**argumentos)


class PitchFrameTests(unittest.TestCase):
    def base(self, **campos):
        valores = dict(session_id="sessao", sequence=0, timestamp_s=-0.1, f0_hz=220.0,
                       is_voiced=True, confidence=0.99, continuity="continuous", display_f0_hz=220.0)
        valores.update(campos)
        return PitchFrame(**valores)

    def test_invariantes_e_imutabilidade(self):
        self.base()
        self.base(f0_hz=None, is_voiced=False, display_f0_hz=None, confidence=None)
        with self.assertRaises(FrozenInstanceError):
            self.base().sequence = 1
        for campos in ({"session_id": ""}, {"sequence": True}, {"timestamp_s": np.nan},
                       {"confidence": 1.1}, {"f0_hz": 0}, {"display_f0_hz": None},
                       {"is_voiced": False}, {"continuity": "broken"}, {"is_voiced": "sim"}):
            with self.subTest(campos=campos), self.assertRaises(ValueError):
                self.base(**campos)

    def test_resultado_yin_invariantes(self):
        dados = dict(session_id="sessao", stream_id="stream", sequencia=0, indice_inicial=0,
                     tempo_centro_relativo_s=0.03, f0_hz=220.0, is_voiced=True, confidence=0.9)
        for campos in ({"is_voiced": False}, {"f0_hz": np.nan}, {"confidence": -1},
                       {"session_id": ""}, {"stream_id": ""}, {"sequencia": False}):
            with self.subTest(campos=campos), self.assertRaises(ValueError):
                ResultadoYIN(**(dados | campos))

    def publicador(self, delta_s=0):
        publicador = PublicadorPitchFrame(delta_s=delta_s)
        publicador.definir_ancoras(session_id="sessao", stream_id="stream",
                                  t_adc_base=10, t_zero_dac=10.1)
        return publicador

    def test_tempo_musical_cadencia_e_sinal_do_delta(self):
        publicador = self.publicador(delta_s=0.02)
        quadros = publicador.processar_bloco(bloco(seno(220, 2048)))
        self.assertEqual(len(quadros), 5)
        for i, quadro in enumerate(quadros):
            self.assertEqual(quadro.sequence, i)
            self.assertAlmostEqual(quadro.timestamp_s, (i*256+511.5)/16000 - 0.1 - 0.02)
            self.assertEqual(quadro.continuity, "continuous")

    def test_origem_absoluta_grande_preserva_precisao_musical(self):
        origem = float(2**40)
        publicador = PublicadorPitchFrame()
        publicador.definir_ancoras(session_id="sessao", stream_id="stream",
                                  t_adc_base=origem, t_zero_dac=origem+0.125)
        quadros = publicador.processar_bloco(bloco(seno(220, 2048), adc_bruto_s=origem))
        for i, quadro in enumerate(quadros):
            self.assertAlmostEqual(quadro.timestamp_s, (i*256+511.5)/16000-0.125, places=12)

    def test_adc_ausente_ou_nao_finito_apos_ancora_e_falha_retida(self):
        for adc in (None, float("nan"), float("inf")):
            with self.subTest(adc=adc):
                publicador = self.publicador()
                with self.assertRaises(RuntimeError):
                    publicador.processar_bloco(bloco(seno(), adc_bruto_s=adc))
                self.assertFalse(publicador.ancorado)
                with self.assertRaises(RuntimeError):
                    publicador.processar_bloco(bloco(seno()))

    def test_pre_ancora_nao_publica_e_inicia_sequencia_em_zero(self):
        publicador = PublicadorPitchFrame()
        self.assertEqual(publicador.processar_bloco(bloco(seno(220, 1024))), [])
        publicador.definir_ancoras(session_id="sessao", stream_id="stream", t_adc_base=10, t_zero_dac=10.1)
        quadros = publicador.processar_bloco(bloco(seno(220, 256), 1024, 1))
        self.assertEqual(quadros[0].sequence, 0)
        self.assertAlmostEqual(quadros[0].timestamp_s, (256+511.5)/16000-0.1)

    def test_ancoras_invalidas_e_mistura_de_sessao(self):
        for adc, dac in ((None, 10), (10, None), (np.nan, 10), (10, np.inf)):
            with self.subTest(adc=adc, dac=dac), self.assertRaises(ValueError):
                PublicadorPitchFrame().definir_ancoras(session_id="s", stream_id="t",
                                                     t_adc_base=adc, t_zero_dac=dac)
        publicador = self.publicador()
        with self.assertRaises(RuntimeError):
            publicador.processar_bloco(bloco(seno(), session_id="outra"))
        self.assertIsNotNone(publicador.erro)

    def test_adc_incoerente_apos_ancora_impede_publicacao(self):
        publicador = self.publicador()
        publicador.processar_bloco(bloco(seno()))
        with self.assertRaises(RuntimeError):
            publicador.processar_bloco(bloco(seno(quantidade=256), 1024, 1, adc_bruto_s=10))
        self.assertIsNotNone(publicador.erro)

    def test_suavizacao_apenas_visual_e_silencio_limpa_historico(self):
        publicador = self.publicador()
        valores = iter((220, 440, 230, None, 330))

        def estimar(atual):
            f0 = next(valores)
            return ResultadoYIN(atual.session_id, atual.stream_id, atual.sequencia,
                                atual.indice_inicial, atual.tempo_centro_relativo_s,
                                f0, f0 is not None, 0.99)

        with patch.object(publicador.estimador, "processar_janela", side_effect=estimar):
            quadros = publicador.processar_bloco(bloco(seno(220, 2048)))
        self.assertEqual([q.f0_hz for q in quadros], [220, 440, 230, None, 330])
        np.testing.assert_allclose([quadros[i].display_f0_hz for i in (0, 1, 2, 4)],
                                   [220, 440, 230, 330])
        self.assertIsNone(quadros[3].display_f0_hz)

    def test_reiniciar_limpa_ancoras_erro_suavizacao_e_sequencia(self):
        publicador = self.publicador()
        publicador.processar_bloco(bloco(seno()))
        publicador.reiniciar()
        self.assertFalse(publicador.ancorado)
        self.assertIsNone(publicador.erro)
        publicador.definir_ancoras(session_id="nova", stream_id="novo", t_adc_base=10, t_zero_dac=10)
        saida = publicador.processar_bloco(bloco(np.zeros(1024), session_id="nova", stream_id="novo"))
        self.assertEqual(saida[0].sequence, 0)
        self.assertIsNone(saida[0].f0_hz)
