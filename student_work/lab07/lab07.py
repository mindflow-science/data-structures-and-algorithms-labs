#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 7. Сравнительный анализ КМП, Рабина–Карпа и Бойера–Мура — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-07 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Соглашения:
- каждая функция поиска возвращает пару (occurrences, comparisons):
  список ВСЕХ индексов вхождений шаблона (включая перекрывающиеся,
  по возрастанию) и число выполненных сравнений символов;
- пустой шаблон считаем не встречающимся: возвращаем ([], 0);
- таблицу плохого символа стройте словарём {символ: индекс}, а не списком
  на 256 позиций — тексты могут содержать произвольные символы Юникода.

Запуск: python lab07-substring-search-starter.py --variant N
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Алгоритмы поиска подстрок (реализуются вручную, без re и str.find
#    в основной части; str.find используется только в эталоне для сверки)
# ---------------------------------------------------------------------------


def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Наивный поиск со сдвигом на одну позицию.

    Худшее время O((n - m + 1) * m) для 1 <= m <= n.
    """
    n = len(text)
    m = len(pattern)
    if m == 0 or m > n:
        return [], 0

    occurrences = []
    comparisons = 0

    for start in range(n - m + 1):
        for offset in range(m):
            comparisons += 1
            if text[start + offset] != pattern[offset]:
                break
        else:
            occurrences.append(start)

    return occurrences, comparisons


def prefix_function(pattern: str) -> list[int]:
    """Построить префикс-функцию за O(m)."""
    pi = [0] * len(pattern)

    for i in range(1, len(pattern)):
        matched = pi[i - 1]
        while matched > 0 and pattern[i] != pattern[matched]:
            matched = pi[matched - 1]
        if pattern[i] == pattern[matched]:
            matched += 1
        pi[i] = matched

    return pi


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Найти все вхождения за O(n + m)."""
    m = len(pattern)
    if m == 0 or m > len(text):
        return [], 0

    pi = prefix_function(pattern)
    occurrences = []
    comparisons = 0
    matched = 0

    for i, char in enumerate(text):
        while True:
            comparisons += 1
            if char == pattern[matched]:
                matched += 1
                break
            if matched == 0:
                break
            matched = pi[matched - 1]

        if matched == m:
            occurrences.append(i - m + 1)
            matched = pi[matched - 1]

    return occurrences, comparisons


def rabin_karp_search(
    text: str, pattern: str, base: int = 256, mod: int = 1_000_000_007
) -> tuple[list[int], int]:
    """Поиск по скользящему хешу с проверкой совпавших окон."""
    n, m = len(text), len(pattern)
    if m == 0 or m > n:
        return [], 0

    pattern_hash = 0
    window_hash = 0
    highest_power = pow(base, m - 1, mod)

    for i in range(m):
        pattern_hash = (pattern_hash * base + ord(pattern[i])) % mod
        window_hash = (window_hash * base + ord(text[i])) % mod

    occurrences = []
    comparisons = 0
    last_start = n - m

    for start in range(last_start + 1):
        if window_hash == pattern_hash:
            for offset in range(m):
                comparisons += 1
                if text[start + offset] != pattern[offset]:
                    break
            else:
                occurrences.append(start)

        if start < last_start:
            outgoing = ord(text[start]) * highest_power
            incoming = ord(text[start + m])
            window_hash = ((window_hash - outgoing) * base + incoming) % mod

    return occurrences, comparisons


def bad_char_table(pattern: str) -> dict[str, int]:
    """Запомнить последний индекс каждого символа шаблона."""
    return {char: i for i, char in enumerate(pattern)}


def good_suffix_shifts(pattern: str) -> list[int]:
    """Сдвиг для совпавшего суффикса, начинающегося с каждого индекса."""
    m = len(pattern)
    shifts = [0] * (m + 1)
    borders = [0] * (m + 1)
    i, j = m, m + 1
    borders[i] = j

    # найти места, куда можно перенести совпавший конец шаблона
    while i > 0:
        while j <= m and pattern[i - 1] != pattern[j - 1]:
            if shifts[j] == 0:
                shifts[j] = j - i
            j = borders[j]
        i -= 1
        j -= 1
        borders[i] = j

    # для остальных случаев совместить конец с началом шаблона
    j = borders[0]
    for i in range(m + 1):
        if shifts[i] == 0:
            shifts[i] = j
        if i == j:
            j = borders[j]

    return shifts


def boyer_moore_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск справа налево с двумя эвристиками сдвига."""
    n, m = len(text), len(pattern)
    if m == 0 or m > n:
        return [], 0

    last = bad_char_table(pattern)
    suffix_shifts = good_suffix_shifts(pattern)
    occurrences = []
    comparisons = 0
    start = 0

    while start <= n - m:
        j = m - 1
        while j >= 0:
            comparisons += 1
            if pattern[j] != text[start + j]:
                break
            j -= 1

        if j < 0:
            occurrences.append(start)
            start += suffix_shifts[0]
        else:
            bad_shift = j - last.get(text[start + j], -1)
            start += max(1, bad_shift, suffix_shifts[j + 1])

    return occurrences, comparisons


# ---------------------------------------------------------------------------
# 2. Репрезентативные тесты и инварианты (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


def reference_occurrences(text: str, pattern: str) -> list[int]:
    """Эталон из стандартной библиотеки: все вхождения через str.find
    с шагом 1 (перекрывающиеся вхождения учитываются)."""
    if not pattern:
        return []
    result = []
    pos = text.find(pattern)
    while pos != -1:
        result.append(pos)
        pos = text.find(pattern, pos + 1)
    return result


def self_check(seed: int = 0) -> None:
    """Проверить результаты поиска и граничные случаи."""
    assert prefix_function("") == []
    assert prefix_function("abcabcd") == [0, 0, 0, 1, 2, 3, 0]
    assert prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3]

    # при модуле 2 хеши символов c и a совпадают
    assert rabin_karp_search("ca", "a", mod=2) == ([1], 2)

    cases = [
        ("", "", []),
        ("", "a", []),
        ("abc", "", []),
        ("abc", "abcd", []),
        ("abc", "d", []),
        ("abc", "abc", [0]),
        ("a", "a", [0]),
        ("aba", "a", [0, 2]),
        ("aaaa", "aa", [0, 1, 2]),
        ("abababa", "aba", [0, 2, 4]),
        ("коткот", "кот", [0, 3]),
        ("Яя", "я", [1]),
    ]

    rng = random.Random(seed)
    for alphabet in ("ab", "abcdefg абв"):
        for _ in range(150):
            text = "".join(rng.choices(alphabet, k=rng.randint(1, 60)))
            pattern = "".join(rng.choices(alphabet, k=rng.randint(1, 7)))
            expected = reference_occurrences(text, pattern)
            cases.append((text, pattern, expected))

    algorithms = (kmp_search, rabin_karp_search, boyer_moore_search)
    for text, pattern, expected in cases:
        assert reference_occurrences(text, pattern) == expected

        baseline, comparisons = naive_search(text, pattern)
        assert baseline == expected, ("naive_search", text, pattern)
        assert comparisons >= 0

        for search in algorithms:
            positions, comparisons = search(text, pattern)
            assert positions == baseline, (search.__name__, text, pattern)
            assert comparisons >= 0

    print("\nЗадание 5.")
    print("Число алгоритмов - 4")
    print(f"Проверено случаев - {len(cases)}")
    print("Префикс-функция - OK")
    print("Проверка коллизии - OK")
    print("Сверка с эталоном - OK")


# ---------------------------------------------------------------------------
# 3. Данные по варианту и бенчмарк (методика — docs/reproducibility.md;
#    полные наборы по варианту генерирует scripts/generate_data.py)
# ---------------------------------------------------------------------------

TEXT_SIZES = (1_000, 3_000, 10_000, 30_000, 100_000)
PATTERN_LENGTHS = (4, 16, 64)
REPEATS = 5
DATA_DIR = Path("data/generated/lab07")
TEXT_FILES = {
    "малый алфавит": "texts_small_alphabet.txt",
    "естественно-подобный": "texts_natural.txt",
}


def load_texts(variant: int) -> dict[str, str]:
    """Загрузить тексты, сгенерированные для нужного варианта."""
    passport = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    if (passport["variant"], passport["seed"]) != (variant, 30 + variant):
        raise ValueError(f"В data/generated/lab07 нет данных варианта {variant}")

    texts = {}
    for name, filename in TEXT_FILES.items():
        text = (DATA_DIR / filename).read_text(encoding="utf-8").removesuffix("\n")
        if len(text) < TEXT_SIZES[-1]:
            raise ValueError(f"Слишком короткий текст в {filename}")
        texts[name] = text

    return texts


def make_patterns(text: str, rng: random.Random) -> list[str]:
    """Взять шаблоны из начала текста, общего для всех его размеров."""
    patterns = []
    for length in PATTERN_LENGTHS:
        start = rng.randrange(TEXT_SIZES[0] - length + 1)
        patterns.append(text[start:start + length])

    return patterns


def bench(search, text: str, pattern: str) -> float:
    """Медиана времени выполнения search(text, pattern) по REPEATS запускам."""
    search(text, pattern)  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        search(text, pattern)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def save_plots(rows: list[dict], results_dir: Path) -> None:
    """Сохранить два графика, по одному для каждой метрики."""
    import matplotlib.pyplot as plt

    for field, y_label in (
        ("comparisons", "Сравнения символов"),
        ("median_ms", "Медианное время, мс"),
    ):
        figure, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")

        for row_index, text_name in enumerate(TEXT_FILES):
            for column, m in enumerate(PATTERN_LENGTHS):
                axis = axes[row_index, column]
                series = {}

                for row in rows:
                    if row["text_type"] == text_name and row["pattern_length"] == m:
                        series.setdefault(row["algorithm"], []).append(row)

                for label, points in series.items():
                    axis.loglog(
                        [point["text_length"] for point in points],
                        [point[field] for point in points],
                        marker="o",
                        label=label,
                    )

                axis.set_title(f"{text_name}, m = {m}")
                axis.set_xlabel("Длина текста n")
                axis.set_ylabel(y_label)
                axis.grid(True, which="both", alpha=0.3)

        axes[0, 0].legend(fontsize=8)
        figure.savefig(results_dir / f"{field}.png", dpi=160)
        plt.close(figure)


def run_benchmarks(variant: int) -> None:
    rng = random.Random(30 + variant)
    texts = load_texts(variant)
    algorithms = (
        ("Наивный", naive_search),
        ("КМП", kmp_search),
        ("Рабин-Карп", rabin_karp_search),
        ("Бойер-Мур", boyer_moore_search),
    )
    rows = []

    for text_name, text in texts.items():
        for pattern in make_patterns(text, rng):
            for n in TEXT_SIZES:
                sample = text[:n]
                expected = reference_occurrences(sample, pattern)

                if n == TEXT_SIZES[-1]:
                    print(f"\n{text_name} | n = {n} | m = {len(pattern)}")
                    print(
                        f"{'Алгоритм':<14} {'Вхождений':>10} "
                        f"{'Сравнений':>11} {'мс':>10}"
                    )

                for name, search in algorithms:
                    occurrences, comparisons = search(sample, pattern)
                    assert occurrences == expected, (name, text_name, n, pattern)
                    median_ms = bench(search, sample, pattern) * 1000

                    rows.append({
                        "text_type": text_name,
                        "text_length": n,
                        "pattern_length": len(pattern),
                        "algorithm": name,
                        "occurrences": len(occurrences),
                        "comparisons": comparisons,
                        "median_ms": round(median_ms, 6),
                    })

                    if n == TEXT_SIZES[-1]:
                        print(
                            f"{name:<14} {len(occurrences):>10} "
                            f"{comparisons:>11} {median_ms:>10.3f}"
                        )

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)
    csv_path = results_dir / "benchmark.csv"

    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    save_plots(rows, results_dir)
    print(f"\nСохранено {len(rows)} результатов в {results_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="ЛР 7. Сравнение поиска подстрок")
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()

    seed = 30 + args.variant
    self_check(seed)
    run_benchmarks(args.variant)


if __name__ == "__main__":
    main()
