#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 1. Верификация ИИ-сгенерированной сортировки — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-01 (Cases) и методикой верификации по шагам 1–4
(docs/ai-verification.md). Проверяемый код лежит рядом, в dz01-ai-code.py;
исправлять его до завершения верификации запрещено.

Запуск: python dz01-verification-starter.py --variant N
"""
from __future__ import annotations

import argparse
import importlib.util
import random
import statistics
import time
from collections import Counter
from pathlib import Path
import argparse
import csv
import importlib.util

# ---------------------------------------------------------------------------
# 0. Загрузка проверяемого кода
# ---------------------------------------------------------------------------
# Имя файла содержит дефисы, поэтому обычный import не подходит —
# модуль загружается по пути через importlib.

AI_CODE_PATH = Path(__file__).with_name("dz01-ai-code.py")


def load_quicksort():
    """Загружает функцию quicksort из соседнего файла dz01-ai-code.py."""
    spec = importlib.util.spec_from_file_location("dz01_ai_code", AI_CODE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.quicksort


quicksort = load_quicksort()

# ---------------------------------------------------------------------------
# 1. Шаг 1 методики: инварианты сортировки
# ---------------------------------------------------------------------------


def is_sorted(a: list[int]) -> bool:
    return all(a[i] <= a[i + 1] for i in range(len(a) - 1))


def same_multiset(a: list[int], b: list[int]) -> bool:
    return Counter(a) == Counter(b)


def check_invariants(original: list[int], result: list[int]) -> list[str]:
    errors = []
    if not is_sorted(result):
        errors.append("нарушен порядок")
    if not same_multiset(original, result):
        errors.append("изменился состав или число повторений")
    return errors


# ---------------------------------------------------------------------------
# 2. Шаг 2 методики: репрезентативные тесты
# ---------------------------------------------------------------------------


def representative_cases(rng: random.Random) -> list[tuple[str, list[int]]]:
    cases = [
        ("Пустой список", []),
        ("Один элемент", [-7]),
        ("Два элемента", [3, -1]),
        ("Два одинаковых элемента", [2, 2]),
        ("Все элементы равны", [4] * 8),
        ("Возрастающий список", list(range(-5, 6))),
        ("Убывающий список", list(range(5, -6, -1))),
        ("Повтор опорного элемента", [2, 1, 2]),
    ]

    for n in (8, 16, 32):
        data = [rng.randint(-8, 8) for _ in range(n)]
        data[-2:] = [-2, -2]
        cases.append(("Случайный список", data))

    return cases


def run_representative_tests(rng: random.Random, sorter=quicksort) -> int:
    cases = representative_cases(rng)
    passed = 0

    for name, data in cases:
        result = sorter(data.copy())
        errors = check_invariants(data, result)
        label = f"{name} (n={len(data)})"

        if errors:
            print(f"[СБОЙ] {label} - {', '.join(errors)}")
            if len(data) <= 3:
                print(f"       {data} -> {result}")
        else:
            passed += 1
            print(f"[OK] {label}")

    print(f"Пройдено - {passed} из {len(cases)}")
    return len(cases) - passed


# ---------------------------------------------------------------------------
# 3. Шаг 3 методики: сравнение с эталоном sorted()
# ---------------------------------------------------------------------------


def compare_with_reference(
    rng: random.Random, runs: int = 300, sorter=quicksort, tag="original"
) -> int:
    sizes = (0, 1, 2, 3, 4, 8, 16, 32, 64)
    failures = 0
    smallest = None
    log_path = Path(__file__).with_name(f"reference_{tag}.txt")

    with log_path.open("w", encoding="utf-8") as log:
        for i in range(runs):
            n = sizes[i % len(sizes)]
            data = [rng.randint(-8, 8) for _ in range(n)]
            if n >= 2 and i % 3 == 2:
                data[-1] = data[0]

            expected = sorted(data)
            result = sorter(data.copy())
            if result == expected:
                continue

            failures += 1
            if smallest is None or n < len(smallest[0]):
                smallest = (data, result, expected)

            lost = Counter(expected) - Counter(result)
            print(f"Тест {i + 1}, n={n}", file=log)
            print(f"Вход - {data}", file=log)
            print(f"Исходная сортировка - {result}", file=log)
            print(f"Эталон sorted() - {expected}", file=log)
            print(f"Потерянные элементы и их количества - {dict(lost)}", file=log)
            if tag == "original":
                print("Строки 29 и 30 исключают из обеих частей все значения, равные pivot.", file=log)
            if tag == "original":
                print("Строка 31 возвращает только одну копию pivot.\n", file=log)

        print(f"Расхождений - {failures} из {runs}", file=log)

    print(f"[OK] Выполнено сравнений - {runs}")
    print(f"[OK] Журнал сохранён - {log_path.name}")
    print(f"Совпадений - {runs - failures}")
    print(f"Расхождений - {failures}")

    if smallest is not None:
        data, result, expected = smallest
        print(f"Кратчайший контрпример - {data}")
        print(f"Исходная сортировка - {result}")
        print(f"Эталон sorted() - {expected}")
        if tag == "original":
            print("Причина - потеря повторов в строках 29-31 файла dz01-ai-code.py")

    return failures


# ---------------------------------------------------------------------------
# 4. Шаг 4 методики: бенчмарк на трёх классах входов
# (методика — docs/reproducibility.md: прогрев, >=5 повторов, медиана)
# ---------------------------------------------------------------------------

SIZES = (32, 64, 128, 256, 512, 1024, 2048)
REPEATS = 5
INPUT_KINDS = ("random", "sorted", "reversed")


def make_input(rng: random.Random, n: int, kind: str) -> list[int]:
    if kind == "random":
        return rng.sample(range(n), n)
    if kind == "reversed":
        return list(range(n - 1, -1, -1))
    return list(range(n))


def bench(fn, data: list[int]) -> float:
    fn(data.copy())  # Прогрев.
    times = []

    for _ in range(REPEATS):
        work = data.copy()
        start = time.perf_counter()
        fn(work)
        times.append(time.perf_counter() - start)

    return statistics.median(times)


def run_benchmarks(seed: int, sorter=quicksort, tag="original") -> int:
    from matplotlib.figure import Figure

    rng = random.Random(seed)
    labels = {
        "random": "Случайный",
        "sorted": "Возрастающий",
        "reversed": "Убывающий",
    }
    series = {kind: [] for kind in INPUT_KINDS}
    csv_path = Path(__file__).with_name(f"benchmark_{tag}.csv")
    graph_path = csv_path.with_suffix(".png")

    columns = "".join(f"{labels[kind]:>16}" for kind in INPUT_KINDS)
    print(f"Медиана {REPEATS} замеров, мс")
    print(f"{'n':>6}{columns}")

    with csv_path.open("w", encoding="utf-8", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["n", "kind", "median_ms", "status"])

        for n in SIZES:
            row = []

            for kind in INPUT_KINDS:
                data = make_input(rng, n, kind)

                try:
                    elapsed = bench(sorter, data) * 1000
                except RecursionError:
                    row.append("RecursionError")
                    writer.writerow([n, kind, "", "RecursionError"])
                else:
                    row.append(f"{elapsed:.3f}")
                    writer.writerow([n, kind, f"{elapsed:.6f}", "ok"])
                    series[kind].append((n, elapsed))

            cells = "".join(f"{cell:>16}" for cell in row)
            print(f"{n:>6}{cells}")

    figure = Figure(figsize=(8, 5), layout="constrained")
    axes = figure.subplots()

    for kind, points in series.items():
        if points:
            sizes, times = zip(*points)
            axes.loglog(sizes, times, marker="o", label=labels[kind])

    axes.set(
        title="Время работы " + ("исходной" if tag == "original" else "исправленной") + " сортировки",
        xlabel="Размер списка, n",
        ylabel="Медианное время, мс",
    )
    axes.grid(True, which="both", alpha=0.3)
    axes.legend()
    figure.savefig(graph_path, dpi=150)

    finished = sum(len(points) for points in series.values())
    print(f"Завершено - {finished} из {len(SIZES) * len(INPUT_KINDS)}")
    print(f"[OK] Таблица - {csv_path.name}")
    print(f"[OK] График - {graph_path.name}")
    return len(SIZES) * len(INPUT_KINDS) - finished


# ---------------------------------------------------------------------------
# 5. Самопроверка каркаса (граничные случаи + сверка с эталоном stdlib)
# ---------------------------------------------------------------------------


def self_check() -> None:
    """Проверяет вспомогательные функции до основной верификации."""
    assert is_sorted([]) and is_sorted([7]) and is_sorted([1, 2, 2, 3])
    assert not is_sorted([3, 1, 2])
    assert same_multiset([], []) and same_multiset([2, 1, 2], [1, 2, 2])
    assert not same_multiset([1, 1, 2], [1, 2, 2])
    rng = random.Random(0)
    for _ in range(100):  # сверка помощников с эталоном стандартной библиотеки
        a = [rng.randint(-20, 20) for _ in range(rng.randint(0, 30))]
        assert is_sorted(sorted(a))          # эталон sorted() упорядочен
        assert same_multiset(a, sorted(a))   # эталон — перестановка входа
    print("self_check: OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant  # вариантность — см. docs/reproducibility.md
    random.seed(seed)
    self_check()
    rng = random.Random(seed)
    run_representative_tests(rng)          # шаги 1–2
    compare_with_reference(rng, runs=300)  # шаг 3
    run_benchmarks(seed)                   # шаг 4
    # TODO: по итогам шагов 1–4 сформулировать в отчёте вердикт о применимости
    # TODO: (принять / принять с доработкой / отклонить), исправить дефекты в копии
    # TODO: файла и подтвердить исправление повторной полной верификацией.


if __name__ == "__main__":
    main()
