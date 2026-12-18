"""Исправленная сортировка для ДЗ 1."""

import random


def quicksort(data: list[int]) -> list[int]:
    """Возвращает отсортированную копию списка."""
    result = data.copy()
    stack = [(0, len(result) - 1)]

    while stack:
        lo, hi = stack.pop()

        while lo < hi:
            pivot = result[random.randrange(lo, hi + 1)]
            left, i, right = lo, lo, hi

            # Слева < pivot, посередине == pivot, справа > pivot.
            while i <= right:
                if result[i] < pivot:
                    result[left], result[i] = result[i], result[left]
                    left += 1
                    i += 1
                elif result[i] > pivot:
                    result[right], result[i] = result[i], result[right]
                    right -= 1
                else:
                    i += 1

            # Сначала обрабатываем меньшую часть, большую кладём в стек.
            if left - lo < hi - right:
                if right + 1 < hi:
                    stack.append((right + 1, hi))
                hi = left - 1
            else:
                if lo < left - 1:
                    stack.append((lo, left - 1))
                lo = right + 1

    return result
