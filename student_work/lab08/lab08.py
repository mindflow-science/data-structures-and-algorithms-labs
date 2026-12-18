#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 8. Хеш-таблица с отдельным цепочечным хешированием — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-08 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Запуск: python lab08-hash-table-starter.py --variant N
"""


from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import statistics
import string
import time
from pathlib import Path

import matplotlib.pyplot as plt

P = 31
OUT = Path(__file__).resolve().parent / "results"

# ---------------------------------------------------------------------------
# 1. Хеш-функции для строковых ключей
# ---------------------------------------------------------------------------

P = 31  # основание полинома (простое число, близкое к размеру алфавита)


def poly_hash(key: str, mod: int) -> int:
    """Учитываем все символы строки и получаем номер бакета."""
    result = 0
    for char in key:
        result = (result * P + ord(char)) % mod
    return result


def bad_hash(key: str, mod: int) -> int:
    """Заведомо плохая хеш-функция: только первый символ ключа.

    Все ключи с общим первым символом попадают в один бакет — используется
    в эксперименте с гистограммой длин цепочек как контрпример.
    """
    return (ord(key[0]) if key else 0) % mod


# ---------------------------------------------------------------------------
# 2. Хеш-таблица с отдельными цепочками
# ---------------------------------------------------------------------------


class HashTable:
    """Хеш-таблица со списками пар в отдельных бакетах."""

    INITIAL_CAPACITY = 8

    def __init__(self, capacity=INITIAL_CAPACITY, hash_fn=poly_hash,
                 max_load_factor=0.75):
        if capacity <= 0:
            raise ValueError("Число бакетов должно быть положительным")
        if not max_load_factor > 0:
            raise ValueError("Порог загрузки должен быть положительным")

        self._buckets = [[] for _ in range(capacity)]
        self._size = 0
        self._hash_fn = hash_fn
        self._max_load_factor = max_load_factor

    def _bucket_index(self, key):
        return self._hash_fn(key, len(self._buckets))

    @property
    def load_factor(self):
        """Среднее число ключей на бакет."""
        return self._size / len(self._buckets)

    def put(self, key, value):
        bucket = self._buckets[self._bucket_index(key)]

        # Обновляем существующую пару.
        for index, (stored_key, _) in enumerate(bucket):
            if stored_key == key:
                bucket[index] = (key, value)
                return

        # Добавляем новую пару и проверяем загрузку
        bucket.append((key, value))
        self._size += 1

        while self.load_factor > self._max_load_factor:
            self._rehash()

    def get(self, key, default=None):
        bucket = self._buckets[self._bucket_index(key)]

        for stored_key, value in bucket:
            if stored_key == key:
                return value

        return default

    def delete(self, key):
        bucket = self._buckets[self._bucket_index(key)]

        for index, (stored_key, _) in enumerate(bucket):
            if stored_key == key:
                del bucket[index]
                self._size -= 1
                return

        raise KeyError(key)

    def __len__(self):
        return self._size

    def _rehash(self):
        """Удвоить число бакетов и перераспределить пары."""
        old_buckets = self._buckets
        self._buckets = [[] for _ in range(2 * len(old_buckets))]

        for bucket in old_buckets:
            for key, value in bucket:
                index = self._bucket_index(key)
                self._buckets[index].append((key, value))

        # Размер сохраняется, новых ключей здесь не появляется

    def chain_lengths(self):
        return [len(bucket) for bucket in self._buckets]


# ---------------------------------------------------------------------------
# 3. Верификация: инварианты, граничные случаи, сверка с dict
# ---------------------------------------------------------------------------


def check_invariants(table):
    seen = set()

    for index, bucket in enumerate(table._buckets):
        for key, _ in bucket:
            assert table._bucket_index(key) == index, "Неверный бакет"
            assert key not in seen, "Повтор ключа"
            seen.add(key)

    assert sum(table.chain_lengths()) == len(table), "Неверный размер"


def random_keys(rng: random.Random, n: int, length: int = 8) -> list[str]:
    """Различные ключи с воспроизводимым порядком."""
    keys, seen = [], set()

    while len(keys) < n:
        key = "".join(
            rng.choice(string.ascii_lowercase)
            for _ in range(length)
        )

        if key not in seen:
            seen.add(key)
            keys.append(key)

    return keys


def self_check(seed: int = 46) -> None:
    folder = Path(__file__).resolve().parents[2] / "data" / "generated"

    manifest = json.loads(
        (folder / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest["seed"] != seed or "pairs" not in manifest["sets"]:
        raise ValueError("Нужен набор pairs для указанного варианта")

    raw = (folder / "pairs_keys.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    keys = list(dict.fromkeys(raw))
    OUT.mkdir(parents=True, exist_ok=True)

    # Проверяем точную границу загрузки
    boundary = HashTable()

    for i in range(6):
        boundary.put(str(i), i)

    assert boundary.load_factor == 0.75
    assert len(boundary._buckets) == 8

    boundary.put("0", -1)
    assert len(boundary) == 6
    assert len(boundary._buckets) == 8

    boundary.put("6", 6)
    assert len(boundary._buckets) == 16
    assert len(boundary) == 7
    assert boundary.get("0") == -1
    assert all(boundary.get(str(i)) == i for i in range(1, 7))
    check_invariants(boundary)

    # Пустая таблица, пустой ключ, None и русский ключ
    edge = HashTable()
    marker = object()
    assert edge.get("нет", marker) is marker

    edge.put("", None)
    edge.put("ключ", 46)
    assert edge.get("", marker) is None
    assert edge.get("ключ") == 46

    edge.delete("")
    edge.delete("ключ")
    assert len(edge) == 0
    check_invariants(edge)

    # Удаление начала, середины и конца цепочки
    for removed in ["alpha", "amber", "atom"]:
        table = HashTable(hash_fn=bad_hash)
        expected = {"alpha": 1, "amber": 2, "atom": 3}

        for key, value in expected.items():
            table.put(key, value)

        table.delete(removed)
        del expected[removed]
        check_invariants(table)

        assert {
            k: v for bucket in table._buckets for k, v in bucket
        } == expected

    # Несколько расширений с каждой хеш-функцией
    for function in [poly_hash, bad_hash]:
        table = HashTable(hash_fn=function)

        for i, key in enumerate(keys[:100]):
            table.put(key, i)

        check_invariants(table)
        assert all(
            table.get(key) == i
            for i, key in enumerate(keys[:100])
        )
        assert table.load_factor <= 0.75
        assert len(table._buckets) > 8

    # Создаём воспроизводимую последовательность операций
    rng = random.Random(seed)
    pool = keys[:200] + ["", "ключ"]

    operations = [
        (
            rng.choice(["put", "get", "delete"]),
            rng.choice(pool),
            rng.choice([None, rng.randint(-1000, 1000)]),
        )
        for _ in range(5000)
    ]

    marker = object()

    for function in [poly_hash, bad_hash]:
        table, expected = HashTable(hash_fn=function), {}

        for operation, key, value in operations:
            if operation == "put":
                table.put(key, value)
                expected[key] = value

            elif operation == "get":
                assert table.get(key, marker) == expected.get(key, marker)

            elif key in expected:
                table.delete(key)
                del expected[key]

            else:
                try:
                    table.delete(key)
                except KeyError:
                    pass
                else:
                    raise AssertionError("Ожидался KeyError")

            # Проверяем структуру и все пары после каждой операции
            check_invariants(table)
            assert {
                k: v for bucket in table._buckets for k, v in bucket
            } == expected

    trace = hashlib.sha256(
        json.dumps(operations, ensure_ascii=False).encode()
    ).hexdigest()

    result = {
        "passed": True,
        "seed": seed,
        "operations_per_hash": len(operations),
        "hash_functions": 2,
        "trace_sha256": trace,
    }
    (OUT / "verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Задание 5.")
    print(f"Seed - {seed}")
    print(f"Случайных операций на каждую хеш-функцию - {len(operations)}")
    print("Хеш-функций проверено - 2")
    print("Инварианты после каждой операции - OK")
    print("Сравнение с dict после каждой операции - OK")
    print("Коллизии, пустой ключ, None, несколько rehash - OK")
    print("Проверка - OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент: гистограмма длин цепочек для двух хеш-функций
# ---------------------------------------------------------------------------


def chain_length_experiment(seed: int, capacity: int = 512) -> None:
    folder = Path(__file__).resolve().parents[2] / "data" / "generated"

    manifest = json.loads(
        (folder / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest["seed"] != seed or "pairs" not in manifest["sets"]:
        raise ValueError("Нужен набор pairs для указанного варианта")

    raw = (folder / "pairs_keys.txt").read_text(
        encoding="utf-8"
    ).splitlines()

    # Сохраняем порядок первого появления ключей
    keys = list(dict.fromkeys(raw))

    # Для повторного ключа остаётся индекс последнего появления
    values = {key: i for i, key in enumerate(raw)}
    OUT.mkdir(parents=True, exist_ok=True)

    summaries, chains = [], []
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4), layout="constrained"
    )

    for ax, name, function in zip(
        axes, ["poly_hash", "bad_hash"], [poly_hash, bad_hash]
    ):
        # Отключаем расширение для честного сравнения
        table = HashTable(capacity, function, float("inf"))

        for key, value in values.items():
            table.put(key, value)

        assert len(table) == len(keys)
        assert len(table._buckets) == capacity
        assert all(table.get(k) == v for k, v in values.items())

        lengths = table.chain_lengths()

        summaries.append({
            "hash": name,
            "records": len(raw),
            "unique": len(keys),
            "duplicates": len(raw) - len(keys),
            "buckets": capacity,
            "alpha": table.load_factor,
            "max_chain": max(lengths),
            "empty": lengths.count(0),
        })

        chains.extend(
            {"hash": name, "bucket": i, "length": length}
            for i, length in enumerate(lengths)
        )

        ax.hist(
            lengths,
            bins=min(30, max(lengths) + 1),
            edgecolor="black",
        )
        ax.set(
            title=name,
            xlabel="Длина цепочки",
            ylabel="Число бакетов",
        )
        ax.text(
            0.97, 0.95,
            f"Максимум - {max(lengths)}\nПустых - {lengths.count(0)}",
            transform=ax.transAxes,
            ha="right",
            va="top",
        )

    for filename, rows in [
        ("chain_summary.csv", summaries),
        ("chain_lengths.csv", chains),
    ]:
        with (OUT / filename).open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    fig.savefig(OUT / "chains.png", dpi=180)
    plt.close(fig)

    print("Задание 3.")
    print(f"Строк в файле - {len(raw)}")
    print(f"Различных ключей - {len(keys)}")
    print(f"Повторных строк - {len(raw) - len(keys)}")
    print(f"Бакетов в каждой таблице - {capacity}")

    for row in summaries:
        print(f"Хеш-функция - {row['hash']}")
        print(f"Максимальная цепочка - {row['max_chain']}")
        print(f"Пустых бакетов - {row['empty']}")

    print("Сохранены chains.png и два CSV")


# ---------------------------------------------------------------------------
# 5. Бенчмарк: среднее время операций от α (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

ALPHAS = [0.1, 0.25, 0.5, 0.75, 1.0, 2.0]
CAPACITY = 4096  # фиксированная ёмкость: α регулируется числом ключей
N_PROBES = 1000  # число операций get в одном замере
REPEATS = 5


def bench(factory, action, n_operations):
    """Прогрев и пять повторов; результат в мкс на операцию."""
    samples = []

    for repeat in range(6):
        # Каждый раз одинаковое начальное состояние вне таймера
        container = factory()

        start = time.perf_counter_ns()
        action(container)
        elapsed = time.perf_counter_ns() - start

        # Первый запуск прогрев
        if repeat > 0:
            samples.append(elapsed / n_operations / 1000)

    return statistics.median(samples), samples


def run_benchmarks(seed: int) -> None:
    folder = Path(__file__).resolve().parents[2] / "data" / "generated"

    manifest = json.loads(
        (folder / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest["seed"] != seed or "pairs" not in manifest["sets"]:
        raise ValueError("Нужен набор pairs для указанного варианта")

    raw = (folder / "pairs_keys.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    keys = list(dict.fromkeys(raw))
    OUT.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    rng.shuffle(keys)

    capacity = 4000
    n_operations = 20000
    alphas = [0.1, 0.25, 0.5, 0.75, 1.0, 2.0]

    if len(keys) < 8000:
        raise ValueError("Нужно хотя бы 8000 различных ключей")

    rows, raw_rows = [], []

    print("Задание 4.")
    print("put - обновление существующего ключа")
    print("Время - мкс на операцию; повторов - 5")

    for alpha in alphas:
        selected = keys[:int(capacity * alpha)]
        probes = rng.choices(selected, k=n_operations)

        def make_table():
            table = HashTable(
                capacity, max_load_factor=float("inf")
            )
            for key in selected:
                table.put(key, 0)
            assert table.load_factor == alpha
            return table

        def make_dict():
            return dict.fromkeys(selected, 0)

        def get_batch(container):
            for key in probes:
                container.get(key)

        def put_table(container):
            for key in probes:
                container.put(key, 1)

        def put_dict(container):
            for key in probes:
                container[key] = 1

        row = {
            "alpha": alpha,
            "n": len(selected),
            "buckets": capacity,
        }

        cases = [
            ("hash_get_us", make_table, get_batch),
            ("dict_get_us", make_dict, get_batch),
            ("hash_put_us", make_table, put_table),
            ("dict_put_us", make_dict, put_dict),
        ]
        rng.shuffle(cases)

        for name, factory, action in cases:
            median, samples = bench(
                factory, action, n_operations
            )
            row[name] = median

            raw_rows.extend(
                {
                    "alpha": alpha,
                    "operation": name,
                    "repeat": i,
                    "us_per_operation": value,
                }
                for i, value in enumerate(samples, start=1)
            )

        fields = [
            "alpha", "n", "buckets",
            "hash_get_us", "dict_get_us",
            "hash_put_us", "dict_put_us",
        ]
        rows.append({name: row[name] for name in fields})

        print(f"alpha - {alpha:.2f}")
        for name in fields[3:]:
            print(f"{name} - {row[name]:.3f}")

    # Сохраняем медианы и все отдельные измерения
    for filename, data in [
        ("benchmark.csv", rows),
        ("benchmark_raw.csv", raw_rows),
    ]:
        with (OUT / filename).open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    # Записываем условия проведения эксперимента
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")

    if cpuinfo.exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )

    environment = {
        "python": platform.python_version(),
        "cpu": cpu,
        "seed": seed,
        "repeats": 5,
        "operations": n_operations,
        "put": "update_existing",
        "rehash": False,
    }
    (OUT / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Строим графики для get и put
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4), layout="constrained"
    )

    for ax, operation in zip(axes, ["get", "put"]):
        for prefix, label in [
            ("hash", "HashTable"),
            ("dict", "dict"),
        ]:
            ax.plot(
                alphas,
                [row[f"{prefix}_{operation}_us"] for row in rows],
                marker="o",
                label=label,
            )

        ax.set(
            title=operation,
            xlabel="alpha нашей HashTable",
            ylabel="Медиана, мкс/операция",
        )
        ax.grid(alpha=0.3)
        ax.legend()

    fig.savefig(OUT / "time_alpha.png", dpi=180)
    plt.close(fig)

    print("Сохранены time_alpha.png, benchmark.csv и benchmark_raw.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=int, required=True)
    args = parser.parse_args()

    seed = 30 + args.variant
    self_check(seed)
    chain_length_experiment(seed)
    run_benchmarks(seed)


if __name__ == "__main__":
    main()
