import unittest
from unittest.mock import patch

import numpy as np

from src.audio_capture import CapturaAudio
from src.pitch import PreProcessadorAudio, PublicadorPitchFrame
from tests.audio_fixtures import StreamSimulado, callback, seno


class IntegracaoTests(unittest.TestCase):
    def test_reproducao_e_ancoras_da_a1_alimentam_a4(self):
        with (patch("src.audio_capture.sd.Stream", StreamSimulado),
              patch("src.audio_capture.sd.query_devices", return_value={"hostapi": 0}),
              patch("src.audio_capture.sd.query_hostapis", return_value={"name": "Simulado"}),
              patch("src.audio_capture.sd.get_portaudio_version", return_value=(0, "Simulado"))):
            captura = CapturaAudio(np.full(4096, 0.2, np.float32))
            captura.iniciar()
            publicador = PublicadorPitchFrame()
            sinal = seno(220, 4096)
            quadros = []
            try:
                for i in range(16):
                    callback(captura, sinal[i*256:(i+1)*256],
                             adc=10+i*0.016, dac=10.05+i*0.016, current=10.025+i*0.016)
                    pacote = captura.obter_bloco(0)
                    if i == 1:
                        captura.iniciar_reproducao()
                    if i == 2:
                        publicador.definir_ancoras(
                            session_id=captura.session_id, stream_id=captura.stream_id,
                            t_adc_base=captura.t_adc_base, t_zero_dac=captura.t_zero_dac)
                    quadros.extend(publicador.processar_bloco(pacote))
                self.assertAlmostEqual(captura.t_zero_dac, 10.082)
                self.assertEqual(len(quadros), 13)
                self.assertFalse(captura.falha_tecnica)
                for i, quadro in enumerate(quadros):
                    self.assertEqual(quadro.sequence, i)
                    self.assertAlmostEqual(quadro.timestamp_s, (i*256+511.5)/16000-0.082)
                    self.assertTrue(quadro.is_voiced)
            finally:
                captura.parar()

    def test_dac_inconsistente_apos_ancora_bloqueia_a4(self):
        captura = CapturaAudio()
        publicador = PublicadorPitchFrame()
        publicador.definir_ancoras(session_id=captura.session_id, stream_id=captura.stream_id,
                                  t_adc_base=10, t_zero_dac=10)
        for i in range(4):
            callback(captura, seno(quantidade=256))
            publicador.processar_bloco(captura.obter_bloco(0))
        callback(captura, seno(quantidade=256), dac=20)
        with self.assertRaises(RuntimeError):
            publicador.processar_bloco(captura.obter_bloco(0))
        self.assertTrue(captura.falha_sincronizacao)
        self.assertFalse(captura.falha_audio)
        self.assertFalse(publicador.ancorado)

    def test_cadeia_real_de_objetos_e_pcm_sintetico(self):
        captura = CapturaAudio()
        publicador = PublicadorPitchFrame()
        quadros = []
        sinal = seno(220, 4096)
        for i in range(16):
            callback(captura, sinal[i*256:(i+1)*256])
            pacote = captura.obter_bloco(0)
            if i == 1:
                publicador.definir_ancoras(session_id=captura.session_id, stream_id=captura.stream_id,
                                          t_adc_base=captura.t_adc_base, t_zero_dac=10.1)
            quadros.extend(publicador.processar_bloco(pacote))
        self.assertEqual(len(quadros), 13)
        for i, quadro in enumerate(quadros):
            self.assertEqual(quadro.sequence, i)
            self.assertEqual(quadro.session_id, captura.session_id)
            self.assertAlmostEqual(quadro.timestamp_s, (i*256+511.5)/16000-0.1)
            self.assertTrue(quadro.is_voiced)
        self.assertLess(abs(quadros[-1].f0_hz - 220), 0.5)

    def test_cadeia_silencio_publica_sem_f0(self):
        captura = CapturaAudio()
        publicador = PublicadorPitchFrame()
        publicador.definir_ancoras(session_id=captura.session_id, stream_id=captura.stream_id,
                                  t_adc_base=10, t_zero_dac=10)
        quadros = []
        for _ in range(8):
            callback(captura)
            quadros.extend(publicador.processar_bloco(captura.obter_bloco(0)))
        self.assertEqual(len(quadros), 5)
        self.assertTrue(all(not q.is_voiced and q.f0_hz is None and q.display_f0_hz is None
                            and q.continuity == "continuous" for q in quadros))

    def test_adc_invalido_preserva_a2_mas_bloqueia_a4(self):
        captura = CapturaAudio()
        pds = PreProcessadorAudio()
        publicador = PublicadorPitchFrame()
        publicador.definir_ancoras(session_id=captura.session_id, stream_id=captura.stream_id,
                                  t_adc_base=10, t_zero_dac=10)
        janelas = []
        for i in range(8):
            callback(captura, seno(220, 256), adc=10)
            pacote = captura.obter_bloco(0)
            janelas.extend(pds.processar_bloco(pacote))
            if i == 0:
                self.assertEqual(publicador.processar_bloco(pacote), [])
            elif i == 1:
                with self.assertRaises(RuntimeError):
                    publicador.processar_bloco(pacote)
        self.assertEqual(len(janelas), 5)
        self.assertTrue(captura.falha_tecnica)
        self.assertIsNone(captura.t_adc_base)
        self.assertIsNotNone(publicador.erro)
        self.assertIsNone(pds.erro)

    def test_perda_na_captura_bloqueia_quadros_inclusive_ja_enfileirados(self):
        captura = CapturaAudio(capacidade_blocos=2)
        publicador = PublicadorPitchFrame()
        for _ in range(3):
            callback(captura)
        with self.assertRaises(RuntimeError):
            publicador.processar_bloco(captura.obter_bloco(0))
        self.assertIsNotNone(publicador.erro)

    def test_fim_da_entrada_nao_inventa_janelas_ou_silencio(self):
        captura = CapturaAudio()
        publicador = PublicadorPitchFrame()
        for _ in range(3):
            callback(captura)
            self.assertEqual(publicador.processar_bloco(captura.obter_bloco(0)), [])
        self.assertIsNone(publicador.erro)
        self.assertFalse(publicador.ancorado)

    def test_reinicio_integrado_nao_mistura_sessoes_nem_estado(self):
        captura = CapturaAudio()
        publicador = PublicadorPitchFrame()
        for tentativa in range(2):
            publicador.definir_ancoras(session_id=captura.session_id, stream_id=captura.stream_id,
                                      t_adc_base=10, t_zero_dac=10)
            quadros = []
            for _ in range(8):
                callback(captura, seno(220, 256) if tentativa == 0 else np.zeros(256, np.float32))
                quadros.extend(publicador.processar_bloco(captura.obter_bloco(0)))
            self.assertEqual([q.sequence for q in quadros], list(range(5)))
            self.assertEqual(quadros[0].session_id, captura.session_id)
            if tentativa == 1:
                self.assertTrue(all(q.f0_hz is None and q.display_f0_hz is None for q in quadros))
                self.assertNotEqual(id_anterior, quadros[0].session_id)
            id_anterior = captura.session_id
            # Mesmo reset usado na abertura de uma nova sessão; sem dispositivo.
            captura._reiniciar_estado()
            publicador.reiniciar()

    def test_troca_de_stream_sem_reinicio_e_rejeitada(self):
        captura = CapturaAudio()
        publicador = PublicadorPitchFrame()
        callback(captura)
        publicador.processar_bloco(captura.obter_bloco(0))
        captura._reiniciar_estado()
        callback(captura)
        with self.assertRaises(RuntimeError):
            publicador.processar_bloco(captura.obter_bloco(0))
