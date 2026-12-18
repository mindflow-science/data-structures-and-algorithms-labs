"""ДЗ 2. Эксперимент с высотой бинарного дерева поиска."""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab05.lab05 import BST, Node, bench


SIZES = (100, 300, 1_000, 3_000, 10_000)
SEARCH_COUNT = 100
OUTPUT_DIR = Path(__file__).resolve().parent


def build_bst(keys: list[int]) -> BST:
    tree = BST()
    for key in keys:
        tree.insert(key)
    return tree


def measure_tree(root: Node | None) -> tuple[int, float]:
    """Возвращает высоту и среднюю глубину узлов за один обход."""
    if root is None:
        return -1, 0.0

    stack = [(root, 0)]
    height = depth_sum = count = 0

    while stack:
        node, depth = stack.pop()
        height = max(height, depth)
        depth_sum += depth
        count += 1

        if node.right is not None:
            stack.append((node.right, depth + 1))
        if node.left is not None:
            stack.append((node.left, depth + 1))

    return height, depth_sum / count


def inorder_keys(root: Node | None) -> list[int]:
    """Обходит узлы в порядке: левое поддерево, узел, правое поддерево."""
    result = []
    stack: list[Node] = []
    node = root

    while node is not None or stack:
        while node is not None:
            stack.append(node)
            node = node.left

        node = stack.pop()
        result.append(node.key)
        node = node.right

    return result


def self_check(seed: int) -> None:
    print("\nЗадание 6. Проверка измерительных функций")
    n = 2_000
    cases = (
        ("Пустое дерево", [], (-1, 0.0)),
        ("Один узел", [42], (0, 0.0)),
        ("Два узла", [1, 2], (1, 0.5)),
        ("Сбалансированное дерево", [2, 1, 3], (1, 2 / 3)),
        ("Цепочка вправо, 2000 узлов", list(range(1, n + 1)),
         (n - 1, (n - 1) / 2)),
        ("Цепочка влево, 2000 узлов", list(range(n, 0, -1)),
         (n - 1, (n - 1) / 2)),
    )

    for number, (label, keys, expected) in enumerate(cases, start=1):
        root = build_bst(keys).root
        actual = measure_tree(root)
        if actual != expected:
            raise SystemExit(
                f"  [ОШИБКА] Тест {number}. {label}. "
                f"Ожидалось {expected}, получено {actual}."
            )
        if inorder_keys(root) != sorted(keys):
            raise SystemExit(f"  [ОШИБКА] Тест {number}. {label}. Ошибка обхода.")
        print(f"  [OK] Тест {number}. {label}")

    number = len(cases) + 1
    rng = random.Random(seed)
    for trial in range(1, 201):
        keys = rng.sample(range(-1_000, 1_000), rng.randint(1, 60))
        tree = build_bst(keys)
        height, _ = measure_tree(tree.root)
        if inorder_keys(tree.root) != sorted(keys) or height != tree.height():
            raise SystemExit(f"  [ОШИБКА] Тест {number}. Случайный набор №{trial}.")

    print(f"  [OK] Тест {number}. 200 случайных наборов, in-order и высота")
    print(f"Пройдено проверок: {number} из {number}")


def bench_search(tree: BST, queries: list[int]) -> float:
    """Медианное время серии поисков в миллисекундах."""
    def run() -> None:
        for key in queries:
            tree.search(key)

    return bench(run) * 1_000


def save_plots(rows: list[dict[str, int | float]]) -> None:
    print("\nЗадание 2. Графики высоты и средней глубины")
    sizes = [row["n"] for row in rows]
    log_values = [row["log2_n"] for row in rows]
    plots = (
        ("h_random", "h_ordered", "Высота BST", "bst_height.png"),
        ("d_random", "d_ordered", "Средняя глубина узлов BST", "bst_avg_depth.png"),
    )

    for random_field, ordered_field, title, filename in plots:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.loglog(sizes, [row[random_field] for row in rows], "o-",
                  label="Случайный порядок")
        ax.loglog(sizes, [row[ordered_field] for row in rows], "s-",
                  label="Упорядоченный поток")
        ax.loglog(sizes, log_values, "--", label="log₂(n)")
        ax.loglog(sizes, sizes, ":", label="n")
        ax.set(title=title, xlabel="Количество узлов n", ylabel="Число рёбер")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / filename, dpi=180)
        plt.close(fig)

        print(f"  {filename} - {title}")
    print("На обоих графиках добавлены опорные кривые log₂(n) и n.")


def run_experiment(seed: int) -> list[dict[str, int | float]]:
    rng = random.Random(seed)
    rows = []

    print("\nЗадание 1. Высота и средняя глубина BST")
    print("h - высота, d - средняя глубина. Обе величины в рёбрах.")
    header = (f"{'n':>6} {'h_случ':>8} {'d_случ':>8} {'h_упор':>8} "
              f"{'d_упор':>8} {'log2(n)':>8}")
    print(header)
    print("-" * len(header))

    for n in SIZES:
        keys = list(range(1, n + 1))
        random_tree = build_bst(rng.sample(keys, n))
        ordered_tree = build_bst(keys)
        h_random, d_random = measure_tree(random_tree.root)
        h_ordered, d_ordered = measure_tree(ordered_tree.root)

        queries = rng.sample(keys, SEARCH_COUNT)
        t_random = bench_search(random_tree, queries)
        t_ordered = bench_search(ordered_tree, queries)
        log2_n = math.log2(n)

        rows.append({
            "n": n,
            "h_random": h_random,
            "d_random": d_random,
            "h_ordered": h_ordered,
            "d_ordered": d_ordered,
            "log2_n": log2_n,
            "search_random_ms": t_random,
            "search_ordered_ms": t_ordered,
        })
        print(f"{n:>6} {h_random:>8} {d_random:>8.2f} {h_ordered:>8} "
              f"{d_ordered:>8.2f} {log2_n:>8.2f}")

    with (OUTPUT_DIR / "bst_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("Таблица сохранена в bst_metrics.csv.")
    return rows


def print_degradation(rows: list[dict[str, int | float]]) -> None:
    print("\nЗадание 3. Почему операции в обычном BST замедляются")
    print("При вставке ключей по возрастанию дерево превращается в цепочку.")
    print("Поиск или удаление последнего ключа и вставка нового максимума")
    print("проходят через всю цепочку. При высоте h = n - 1 это O(n) шагов.")
    print(f"\nМедианное время серии из {SEARCH_COUNT} поисков, мс")
    print(f"{'n':>6} {'случайный порядок':>18} {'по возрастанию':>16}")
    for row in rows:
        print(f"{row['n']:>6} {row['search_random_ms']:>18.3f} "
              f"{row['search_ordered_ms']:>16.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ДЗ 2. Эксперимент с высотой BST")
    parser.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = parser.parse_args()

    seed = 30 + args.variant
    print(f"ДЗ 2. Высота BST | Вариант {args.variant} | seed = {seed}")
    rows = run_experiment(seed)
    save_plots(rows)
    print_degradation(rows)
    self_check(seed)


if __name__ == "__main__":
    main()