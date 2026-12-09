"""Persistência local de ranking por música e geral (JSON, somente stdlib)."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import threading

from src.contracts import RankingEntry


def calcular_grade(score: float, accuracy_pct: float | None = None) -> str:
    if score >= 980.0 and (accuracy_pct is None or accuracy_pct >= 98.0):
        return "SS"
    if score >= 900.0:
        return "S"
    if score >= 750.0:
        return "A"
    if score >= 550.0:
        return "B"
    return "C"


def normalizar_nome_jogador(nome: str | None) -> str:
    limpo = " ".join((nome or "").split()).strip()
    if not limpo:
        return "Jogador"
    return limpo[:24]


class RepositorioRanking:
    """Armazena pontuações oficiais em disco de forma segura entre threads."""

    def __init__(self, caminho: Path, *, max_registros: int = 250) -> None:
        self.caminho = Path(caminho)
        self._max = int(max_registros)
        self._lock = threading.Lock()
        self._entradas: list[RankingEntry] = self._carregar()

    def _carregar(self) -> list[RankingEntry]:
        if not self.caminho.is_file():
            return []
        try:
            bruto = json.loads(self.caminho.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(bruto, list):
            return []
        lista: list[RankingEntry] = []
        for item in bruto:
            if not isinstance(item, dict):
                continue
            try:
                lista.append(RankingEntry(
                    player_name=str(item["player_name"]),
                    song_id=str(item["song_id"]),
                    song_title=str(item["song_title"]),
                    difficulty=str(item["difficulty"]),
                    score=float(item["score"]),
                    accuracy_pct=float(item["accuracy_pct"]),
                    max_combo=int(item["max_combo"]),
                    grade=str(item["grade"]),
                    recorded_at=str(item["recorded_at"]),
                ))
            except (KeyError, TypeError, ValueError):
                continue
        lista.sort(key=lambda e: (-e.score, -e.accuracy_pct, -e.max_combo))
        return lista[:self._max]

    def _salvar(self) -> None:
        self.caminho.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.caminho.with_suffix(".tmp")
        dados = [asdict(e) for e in self._entradas]
        tmp.write_text(json.dumps(dados, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.caminho)

    def registrar(
        self,
        *,
        player_name: str,
        song_id: str,
        song_title: str,
        difficulty: str,
        score: float,
        accuracy_pct: float,
        max_combo: int,
    ) -> int:
        nome = normalizar_nome_jogador(player_name)
        grade = calcular_grade(score, accuracy_pct)
        agora = datetime.now().strftime("%d/%m %H:%M")
        novo = RankingEntry(
            player_name=nome,
            song_id=song_id,
            song_title=song_title,
            difficulty=difficulty,
            score=float(score),
            accuracy_pct=float(accuracy_pct),
            max_combo=int(max_combo),
            grade=grade,
            recorded_at=agora,
        )
        with self._lock:
            self._entradas.append(novo)
            self._entradas.sort(key=lambda e: (-e.score, -e.accuracy_pct, -e.max_combo))
            self._entradas = self._entradas[:self._max]
            self._salvar()
            mesma_musica = [e for e in self._entradas if e.song_id == song_id]
            try:
                return mesma_musica.index(novo) + 1
            except ValueError:
                return 1

    def listar(self, song_id: str | None = None, limite: int = 50) -> tuple[RankingEntry, ...]:
        with self._lock:
            itens = self._entradas if song_id is None else [e for e in self._entradas if e.song_id == song_id]
            return tuple(itens[:limite])
