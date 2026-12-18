#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 4. Кейс hh.ru «Семантический подбор резюме и вакансий» — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-04 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Запуск:  python dz04-semantic-matching-starter.py --variant N
Данные:  python scripts/generate_data.py --variant N --only embeddings
         (из корня репозитория). Для отладки заготовка использует встроенный
         генератор кластерных псевдо-эмбеддингов с тем же seed; итоговые
         замеры и recall@k в отчёте — на данных своего варианта.
"""
from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import random
import statistics
import time
from pathlib import Path

import numpy as np

Vector = list[float] | np.ndarray
Matrix = list[Vector] | np.ndarray

# ---------------------------------------------------------------------------
# 0. Параметры и отладочные данные: кластерные псевдо-эмбеддинги «профессий»
# ---------------------------------------------------------------------------

K = 10
M_BITS = (4, 8, 12, 16)
REPEATS = 5
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "generated"


def read_embeddings(path: Path) -> tuple[list[str], np.ndarray]:
    ids = []
    vectors = []
    with path.open(encoding="utf-8", newline="") as file:
        rows = csv.reader(file)
        next(rows)  # заголовок: id, d00, d01, ...
        for row_id, *coordinates in rows:
            ids.append(row_id)
            vectors.append([float(value) for value in coordinates])
    return ids, np.array(vectors, dtype=float)


def load_data(variant: int):
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest["variant"] != variant
        or manifest["seed"] != 30 + variant
        or "embeddings" not in manifest["sets"]
    ):
        raise ValueError("Сначала сгенерируй embeddings для указанного варианта.")

    resume_ids, resumes = read_embeddings(DATA_DIR / "embeddings_resumes.csv")
    vacancy_ids, vacancies = read_embeddings(DATA_DIR / "embeddings_vacancies.csv")
    truth_path = DATA_DIR / "embeddings_ground_truth.json"
    matches = json.loads(truth_path.read_text(encoding="utf-8"))["matches"]
    return resume_ids, resumes, vacancy_ids, vacancies, matches


def show_data(variant: int) -> None:
    resume_ids, resumes, vacancy_ids, vacancies, matches = load_data(variant)
    first_resume = resume_ids[0]
    relevant = matches[first_resume]

    print("ЗАДАНИЕ 1. ДАННЫЕ")
    print(f"Резюме: {len(resumes)} | Вакансии: {len(vacancies)}")
    print(f"Координат в векторе: {vacancies.shape[1]}")
    print(f"Первое резюме: {first_resume} → {resumes[0, :4].tolist()} ...")
    print(f"Первая вакансия: {vacancy_ids[0]} → {vacancies[0, :4].tolist()} ...")
    print(f"Релевантных вакансий для {first_resume}: {len(relevant)}")
    print("Первые три из эталона:", ", ".join(relevant[:3]))


# ---------------------------------------------------------------------------
# 1. Точный поиск: косинусная близость и линейный скан
#    (векторные операции можно ускорить numpy, логика поиска — собственная)
# ---------------------------------------------------------------------------


def cosine_scores(query: Vector, vectors: np.ndarray) -> np.ndarray:
    query = np.asarray(query, dtype=float)
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)

    if np.any(norms == 0):
        raise ValueError("Косинусная близость нулевого вектора не определена.")

    dots = np.einsum("ij,j->i", vectors, query)
    return dots / norms


def cosine_similarity(u: Vector, v: Vector) -> float:
    return float(cosine_scores(u, np.asarray([v], dtype=float))[0])


def select_top_k(scores, indices, k: int) -> list[int]:
    best = []

    for index, score in zip(indices, scores):
        candidate = (float(score), -index)
        if len(best) < k:
            heapq.heappush(best, candidate)
        elif candidate > best[0]:
            heapq.heapreplace(best, candidate)

    return [-negative_index for _, negative_index in sorted(best, reverse=True)]


def exact_top_k(query: Vector, base: Matrix, k: int) -> list[int]:
    if k <= 0 or len(base) == 0:
        return []

    scores = cosine_scores(query, np.asarray(base, dtype=float))
    return select_top_k(scores, range(len(base)), k)


# ---------------------------------------------------------------------------
# 2. Ускорение: LSH-подпись случайными гиперплоскостями
#    + собственная хеш-таблица бакетов (по образцу ЛР 8)
# ---------------------------------------------------------------------------


def random_hyperplanes(m: int, dim: int, rng: random.Random) -> np.ndarray:
    normals = [
        [rng.gauss(0.0, 1.0) for _ in range(dim)]
        for _ in range(m)
    ]
    return np.asarray(normals, dtype=float).reshape(m, dim)


def lsh_signature(vector: Vector, planes: np.ndarray) -> int:
    signature = 0
    products = planes @ np.asarray(vector, dtype=float)
    for bit, product in enumerate(products):
        if product >= 0:
            signature |= 1 << bit
    return signature


class BucketHashTable:
    def __init__(self, n_slots: int = 1024) -> None:
        self._slots: list[list[tuple[int, list[int]]]] = [
            [] for _ in range(n_slots)
        ]

    def _slot_index(self, signature: int) -> int:
        return signature % len(self._slots)

    def add(self, signature: int, index: int) -> None:
        chain = self._slots[self._slot_index(signature)]
        for key, indices in chain:
            if key == signature:
                indices.append(index)
                return
        chain.append((signature, [index]))

    def get(self, signature: int) -> list[int]:
        chain = self._slots[self._slot_index(signature)]
        for key, indices in chain:
            if key == signature:
                return indices
        return []


def build_index(vacancies: Matrix, planes: np.ndarray) -> BucketHashTable:
    table = BucketHashTable(n_slots=max(1, len(vacancies)))
    for index, vector in enumerate(vacancies):
        table.add(lsh_signature(vector, planes), index)
    return table


def lsh_top_k(query: Vector, base: Matrix, k: int, planes: np.ndarray,
              table: BucketHashTable) -> list[int]:
    indices = table.get(lsh_signature(query, planes))
    if k <= 0 or not indices:
        return []

    candidates = np.asarray(base, dtype=float)[indices]
    scores = cosine_scores(query, candidates)
    return select_top_k(scores, indices, k)



def recall_at_k(exact_ids: list[int], approx_ids: list[int]) -> float:
    if not exact_ids:
        return 1.0

    common = set(exact_ids).intersection(approx_ids)
    return len(common) / len(exact_ids)


# ---------------------------------------------------------------------------
# 3. Репрезентативные тесты и сверка с эталоном (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


def _reference_cosine(u: Vector, v: Vector) -> float:
    """Эталон из стандартной библиотеки: косинус через math.fsum и math.sqrt."""
    dot = math.fsum(x * y for x, y in zip(u, v))
    norm_u = math.sqrt(math.fsum(x * x for x in u))
    norm_v = math.sqrt(math.fsum(y * y for y in v))
    return dot / (norm_u * norm_v)


def _reference_top_k(query: Vector, base: list[Vector], k: int) -> list[int]:
    """Эталон точного поиска: sorted() по убыванию косинуса, при равенстве — индекс."""
    order = sorted(range(len(base)),
                   key=lambda i: (-_reference_cosine(query, base[i]), i))
    return order[:k]


def self_check() -> None:
    """Граничные и типовые случаи + сверка с эталонами из стандартной библиотеки."""
    # --- косинусная близость: сонаправленные, ортогональные, противоположные ---
    assert math.isclose(cosine_similarity([1.0, 0.0], [2.0, 0.0]), 1.0)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 3.0]), 0.0,
                        abs_tol=1e-12)
    assert math.isclose(cosine_similarity([1.0, 2.0], [-1.0, -2.0]), -1.0)

    # --- точный поиск: граничные случаи ---
    assert exact_top_k([1.0, 0.0], [[5.0, 0.0]], 1) == [0]          # база из одного
    assert exact_top_k([1.0, 0.0], [[1.0, 1.0], [1.0, 0.1]], 5) == [1, 0]  # k > базы

    # --- точный поиск: сверка с эталоном sorted()+math на случайных входах ---
    rng = random.Random(0)
    for _ in range(200):
        base = [[rng.gauss(0.0, 1.0) for _ in range(5)]
                for _ in range(rng.randint(1, 40))]
        query = [rng.gauss(0.0, 1.0) for _ in range(5)]
        k = rng.randint(1, len(base) + 2)
        assert exact_top_k(query, base, k) == _reference_top_k(query, base, k)

    # --- LSH-подпись: диапазон и инвариантность к масштабу ---
    planes = random_hyperplanes(6, 5, random.Random(2))
    assert len(planes) == 6 and all(len(p) == 5 for p in planes)
    vec = [0.5, -1.0, 2.0, 0.1, -0.3]
    sig = lsh_signature(vec, planes)
    assert 0 <= sig < 2 ** 6
    assert lsh_signature([2.0 * x for x in vec], planes) == sig

    # --- собственная хеш-таблица против эталона dict (мало слотов => коллизии) ---
    table = BucketHashTable(n_slots=8)
    reference: dict[int, list[int]] = {}
    rng = random.Random(1)
    for idx in range(300):
        signature = rng.randrange(64)
        table.add(signature, idx)
        reference.setdefault(signature, []).append(idx)
    for signature in range(64):
        assert table.get(signature) == reference.get(signature, [])

    # --- recall@k: полное совпадение, пустое пересечение, половина ---
    assert recall_at_k([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert recall_at_k([1, 2, 3, 4], [5, 6, 7, 8]) == 0.0
    assert recall_at_k([1, 2, 3, 4], [1, 2, 9, 9]) == 0.5
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент: время запроса и recall@k при разных m
#    (методика бенчмаркинга — docs/reproducibility.md)
# ---------------------------------------------------------------------------


def bench_per_query(fn, queries: list[Vector]) -> float:
    """Медиана времени одного запроса по REPEATS прогонам серии, с прогревом."""
    fn(queries[0])  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for q in queries:
            fn(q)
        times.append((time.perf_counter() - t0) / len(queries))
    return statistics.median(times)


def run_experiment(variant: int) -> None:
    _, resumes, _, vacancies, _ = load_data(variant)

    def exact_search(query):
        return exact_top_k(query, vacancies, K)

    exact_answers = [exact_search(query) for query in resumes]
    exact_time = bench_per_query(exact_search, resumes)
    results = [("Точный поиск", exact_time * 1000, 1.0, len(vacancies))]

    all_planes = random_hyperplanes(
        max(M_BITS), vacancies.shape[1], random.Random(30 + variant)
    )

    for m in M_BITS:
        planes = all_planes[:m]
        table = build_index(vacancies, planes)

        def lsh_search(query):
            return lsh_top_k(query, vacancies, K, planes, table)

        elapsed = bench_per_query(lsh_search, resumes)
        recall = statistics.fmean(
            recall_at_k(exact, lsh_search(query))
            for exact, query in zip(exact_answers, resumes)
        )
        candidates = statistics.fmean(
            len(table.get(lsh_signature(query, planes)))
            for query in resumes
        )
        results.append((f"LSH m={m}", elapsed * 1000, recall, candidates))

    print("Задание 4")
    print(f"Запросов: {len(resumes)}")
    print(f"Медиана {REPEATS} повторов после прогрева\n")

    recall_title = f"Recall@{K}"
    print(f"{'Метод':<15} {'мс/запрос':>10} {recall_title:>10} {'Кандидатов':>12}")
    for method, millis, recall, candidates in results:
        print(f"{method:<15} {millis:>10.4f} {recall:>10.4f} {candidates:>12.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="ДЗ 4")
    ap.add_argument("--variant", type=int, default=16, help="номер варианта")
    args = ap.parse_args()
    run_experiment(args.variant)


if __name__ == "__main__":
    main()
