#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 3. Обнаружение аномалий в журналах событий ОС (кейс ГК «Астра»).

Вариант 16, seed 46. Команды выполняются из корня репозитория.

1. Сгенерировать журнал и файл ответов:
   .venv/bin/python scripts/generate_data.py --variant 16 --only logs

2. Запустить обработку журнала:
   .venv/bin/python -m student_work.dz03.dz03

Журнал хранится в data/generated/logs_events.csv.
Файл logs_answers.json открывается на этапе итоговой сверки.
Терминал выводит результаты заданий 2, 3, 4 и 6 после всех вычислений.
Таблицы и график для отчёта сохраняются в student_work/dz03/results.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.generate_data import SIGNATURES
from student_work.lab07.lab07 import kmp_search
from student_work.lab08.lab08 import HashTable

# Запись журнала: (timestamp, process, event_type, details)
Record = tuple[float, str, str, str]
Window = tuple[float, float, int]
Hit = tuple[int, str, int]

DATA = ROOT / "data" / "generated"
RESULTS = Path(__file__).resolve().parent / "results"
WINDOW = 10  # ширина скользящего окна, секунд
THRESHOLD = 15
EVENT_TYPES = ("login", "net_conn", "exec")
PATTERNS = tuple(text for group in SIGNATURES for _, text in group["steps"])

# ---------------------------------------------------------------------------
# 1. Хеш-таблица с цепочечным хешированием (из ЛР 8)
# ---------------------------------------------------------------------------


def frequency_key(process: str, event_type: str) -> str:
    """Кодирует пару строк для хеш-таблицы из ЛР 8."""
    return f"{len(process)}:{process}{event_type}"

# ---------------------------------------------------------------------------
# 2. Этапы детектора аномалий
# ---------------------------------------------------------------------------


def parse_log(path: Path) -> list[Record]:
    records = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter=";")
        if reader.fieldnames != ["timestamp", "process", "event_type", "details"]:
            raise ValueError("Некорректный заголовок журнала")

        for row in reader:
            try:
                stamp = float(row["timestamp"])
            except ValueError:
                date = datetime.fromisoformat(row["timestamp"])
                if date.tzinfo is None:
                    date = date.replace(tzinfo=timezone.utc)
                stamp = date.timestamp()

            if records and stamp < records[-1][0]:
                raise ValueError(f"Нарушен порядок времени в строке {reader.line_num}")

            records.append((stamp, row["process"], row["event_type"], row["details"]))
    return records


def event_frequencies(records: list[Record]) -> dict[tuple[str, str], int]:
    table = HashTable()
    pairs = set()

    for _, process, event_type, _ in records:
        pairs.add((process, event_type))
        key = frequency_key(process, event_type)
        table.put(key, table.get(key, 0) + 1)

    return {(p, e): table.get(frequency_key(p, e), 0) for p, e in pairs}


def burst_windows(times: list[float], threshold: int) -> list[Window]:
    windows = []
    left = right = 0

    for start in times:
        end = start + WINDOW
        while times[left] < start:
            left += 1
        while right < len(times) and times[right] < end:
            right += 1

        count = right - left
        if count > threshold:
            windows.append((start, end, count))
    return windows


def detect_bursts(records: list[Record]) -> dict[str, list[Window]]:
    times = {kind: [] for kind in EVENT_TYPES}
    for stamp, _, kind, _ in records:
        if kind in times:
            times[kind].append(stamp)
    return {kind: burst_windows(stamps, THRESHOLD) for kind, stamps in times.items()}


def find_all(text: str, pattern: str) -> list[int]:
    if not pattern or len(pattern) > len(text):
        return []
    positions, _ = kmp_search(text, pattern)
    return positions


def find_signatures(records: list[Record]) -> list[Hit]:
    hits = []
    for index, (_, _, _, details) in enumerate(records):
        for pattern in PATTERNS:
            for position in find_all(details, pattern):
                hits.append((index, pattern, position))
    return hits


def detected_positions(
    records: list[Record], bursts: dict[str, list[Window]], hits: list[Hit]
) -> set[int]:
    found = {index for index, _, _ in hits}
    cursors = dict.fromkeys(bursts, 0)

    for index, (stamp, _, kind, _) in enumerate(records):
        if kind not in bursts:
            continue

        windows = bursts[kind]
        cursor = cursors[kind]
        while cursor < len(windows) and stamp >= windows[cursor][1]:
            cursor += 1
        cursors[kind] = cursor

        if cursor < len(windows) and stamp >= windows[cursor][0]:
            found.add(index)
    return found


def load_answer_positions(path: Path) -> set[int]:
    """Возвращает индексы строк с аномалиями из файла ответов."""
    answers = json.loads(path.read_text(encoding="utf-8"))
    expected = set()

    for burst in answers["bursts"]:
        expected.update(range(burst["start_index"], burst["end_index"] + 1))
    for signature in answers["signatures"]:
        expected.update(signature["indices"])
    return expected


def detector_metrics(found: set[int], expected: set[int]):
    true_positives = len(found & expected)
    false_positives = sorted(found - expected)
    false_negatives = sorted(expected - found)
    precision = true_positives / len(found) if found else 0.0
    recall = true_positives / len(expected) if expected else 0.0
    return true_positives, false_positives, false_negatives, precision, recall

# ---------------------------------------------------------------------------
# 3. Наивные эталоны для сверки
# ---------------------------------------------------------------------------


def _naive_burst_windows(times: list[float], threshold: int) -> list[Window]:
    expected = []
    for start in times:
        end = start + WINDOW
        count = sum(start <= stamp < end for stamp in times)
        if count > threshold:
            expected.append((start, end, count))
    return expected


def _naive_substring_positions(text: str, pattern: str) -> list[int]:
    positions = []
    position = text.find(pattern)
    while position != -1:
        positions.append(position)
        position = text.find(pattern, position + 1)
    return positions

# ---------------------------------------------------------------------------
# 4. Репрезентативные тесты и инварианты
# ---------------------------------------------------------------------------


def self_check(records: list[Record], frequencies: dict) -> None:
    expected = Counter((p, e) for _, p, e, _ in records)
    assert frequencies == expected, "Задание 2: частоты расходятся с Counter"

    assert burst_windows([0, 0, 10], 1) == [(0, 10, 2), (0, 10, 2)]
    assert burst_windows([0, 1], 2) == []
    assert find_all("aaaa", "aa") == [0, 1, 2]
    assert find_all("abc", "") == []

    rng = random.Random(46)
    for size in range(100):
        times = sorted(rng.randrange(70) for _ in range(size % 25))
        threshold = size % 6
        assert burst_windows(times, threshold) == _naive_burst_windows(times, threshold)

        text = "".join(rng.choices("abc", k=size % 40))
        pattern = "".join(rng.choices("abc", k=1 + size % 7))
        assert find_all(text, pattern) == _naive_substring_positions(text, pattern)

# ---------------------------------------------------------------------------
# 5. Бенчмарк этапов детектора
# ---------------------------------------------------------------------------


REPEATS = 5


def save_csv(name, header, rows):
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(header)
        writer.writerows(rows)


def bench(function, records):
    function(records)
    times = []
    for _ in range(REPEATS):
        start = perf_counter()
        function(records)
        times.append((perf_counter() - start) * 1000)
    return median(times)


def run_benchmarks(records, frequencies, bursts, hits):
    RESULTS.mkdir(exist_ok=True)

    save_csv("frequencies.csv", ("process", "event_type", "count"), (
        (process, kind, count)
        for (process, kind), count in sorted(frequencies.items())
    ))
    save_csv("windows.csv", ("event_type", "start_s", "end_s", "count"), (
        (kind, start, end, count)
        for kind, windows in bursts.items()
        for start, end, count in windows
    ))
    save_csv("signatures.csv", ("line_index", "signature", "position"), hits)

    rows = []
    for size in (1_000, 3_000, 10_000, 30_000, 100_000):
        if size <= len(records):
            sample = records[:size]
            rows.append((
                size,
                bench(event_frequencies, sample),
                bench(detect_bursts, sample),
                bench(find_signatures, sample),
            ))
    save_csv("benchmark.csv", ("n", "frequency_ms", "burst_ms", "kmp_ms"), rows)

    if rows:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        sizes, frequency_ms, burst_ms, kmp_ms = zip(*rows)
        fig, ax = plt.subplots()
        ax.loglog(sizes, frequency_ms, "o-", label="Частоты")
        ax.loglog(sizes, burst_ms, "o-", label="Всплески")
        ax.loglog(sizes, kmp_ms, "o-", label="КМП")
        ax.set(xlabel="Число записей", ylabel="Медиана времени, мс")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(RESULTS / "benchmark.png", dpi=150)
        plt.close(fig)

# ---------------------------------------------------------------------------
# 6. Точка входа
# ---------------------------------------------------------------------------


def main() -> None:
    records = parse_log(DATA / "logs_events.csv")
    frequencies = event_frequencies(records)
    self_check(records, frequencies)

    bursts = detect_bursts(records)
    hits = find_signatures(records)
    run_benchmarks(records, frequencies, bursts, hits)

    found = detected_positions(records, bursts, hits)
    expected = load_answer_positions(DATA / "logs_answers.json")
    tp, fp, fn, precision, recall = detector_metrics(found, expected)

    print("Задание 2 - частоты событий")
    print(f"  Разных пар «процесс, тип события»: {len(frequencies)}")
    print(f"  Учтено событий: {sum(frequencies.values())}")
    print("  Сверка с Counter: OK")

    print("\nЗадание 3 - всплески")
    for kind, windows in bursts.items():
        print(f"  {kind}: {len(windows)}")
    print(f"  Всего окон: {sum(map(len, bursts.values()))}")
    print("  Сверка с наивным окном: OK")

    print("\nЗадание 4 - поиск сигнатур (КМП)")
    print(f"  Вхождений: {len(hits)}")
    print(f"  Строк с сигнатурами: {len({index for index, _, _ in hits})}")
    print("  Сверка со str.find и проверка перекрытий: OK")

    print("\nЗадание 6 - верификация")
    print(f"  Верно найдено (TP): {tp}")
    print(f"  Ложные срабатывания (FP): {len(fp)}")
    print(f"  Пропуски (FN): {len(fn)}")
    print(f"  Точность: {precision:.2%}")
    print(f"  Полнота: {recall:.2%}")
    print(f"  Индексы ложных срабатываний: {fp}")
    print(f"  Индексы пропусков: {fn}")


if __name__ == "__main__":
    main()