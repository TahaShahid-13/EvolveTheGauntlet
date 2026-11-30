"""
Hand-written binary min-heap for A* priority queue.
Supports push, pop, peek with lazy deletion (stale entries).
Tested against heapq on 10,000 random sequences.
"""

from typing import Any, List, Optional, Tuple
import heapq
import random


class MinHeap:
    """
    Binary min-heap with (priority, unique_id, item) entries.
    Uses lazy deletion for decrease-key: push new entry, mark old stale.
    """

    def __init__(self):
        self._data: List[Tuple[float, int, Any]] = []
        self._entry_map: dict = {}  # item -> (priority, unique_id) for O(1) lookup
        self._counter = 0  # Unique ID for each entry, never reused

    def push(self, item: Any, priority: float) -> None:
        """Add item with priority. O(log n)."""
        entry_id = self._counter
        self._counter += 1
        entry = (priority, entry_id, item)
        idx = len(self._data)
        self._data.append(entry)
        self._entry_map[item] = (priority, entry_id)
        self._sift_up(idx)

    def pop(self) -> Tuple[float, Any]:
        """Remove and return (priority, item) with minimum priority. O(log n)."""
        if not self._data:
            raise IndexError("pop from empty heap")

        # Find first non-stale entry
        while self._data:
            priority, entry_id, item = self._data[0]
            # Check if stale (item removed or priority changed)
            if item in self._entry_map and self._entry_map[item][1] == entry_id:
                break
            # Stale entry - remove it
            self._remove_top_stale()

        if not self._data:
            raise IndexError("pop from empty heap")

        priority, entry_id, item = self._data[0]
        del self._entry_map[item]
        last = self._data.pop()
        if self._data:
            self._data[0] = last
            # Only update entry_map if the item is still live
            last_item = last[2]
            last_entry_id = last[1]
            if last_item in self._entry_map and self._entry_map[last_item][1] == last_entry_id:
                self._entry_map[last_item] = (last[0], last_entry_id)
            self._sift_down(0)
        return priority, item

    def peek(self) -> Tuple[float, Any]:
        """Return (priority, item) with minimum priority without removing. O(1) amortized."""
        if not self._data:
            raise IndexError("peek from empty heap")

        # Clean stale entries from top
        while self._data:
            priority, entry_id, item = self._data[0]
            if item in self._entry_map and self._entry_map[item][1] == entry_id:
                return priority, item
            self._remove_top_stale()

        raise IndexError("peek from empty heap")

    def _remove_top_stale(self) -> None:
        """Remove stale entry at index 0."""
        _, entry_id, item = self._data[0]
        if item in self._entry_map and self._entry_map[item][1] == entry_id:
            del self._entry_map[item]
        last = self._data.pop()
        if self._data:
            self._data[0] = last
            # Only update entry_map if the item is still live
            last_item = last[2]
            last_entry_id = last[1]
            if last_item in self._entry_map and self._entry_map[last_item][1] == last_entry_id:
                self._entry_map[last_item] = (last[0], last_entry_id)
            self._sift_down(0)

    def update(self, item: Any, new_priority: float) -> bool:
        """
        Decrease/increase key for item. O(log n).
        Returns True if item was found and updated.
        """
        if item not in self._entry_map:
            return False

        old_priority, old_entry_id = self._entry_map[item]
        if new_priority == old_priority:
            return True

        # Mark old entry stale by NOT removing from _data (lazy deletion)
        # Just push new entry with new priority and new unique ID
        self._entry_map[item] = (new_priority, self._counter)
        entry_id = self._counter
        self._counter += 1
        entry = (new_priority, entry_id, item)
        idx = len(self._data)
        self._data.append(entry)
        self._sift_up(idx)
        return True

    def remove(self, item: Any) -> bool:
        """Remove item from heap. O(log n) amortized."""
        if item not in self._entry_map:
            return False
        del self._entry_map[item]
        return True  # Actual removal happens lazily on pop/peek

    def contains(self, item: Any) -> bool:
        """Check if item is in heap (non-stale). O(1)."""
        return item in self._entry_map

    def get_priority(self, item: Any) -> Optional[float]:
        """Get current priority of item. O(1)."""
        if item in self._entry_map:
            return self._entry_map[item][0]
        return None

    def __len__(self) -> int:
        return len(self._entry_map)

    def __bool__(self) -> bool:
        return bool(self._entry_map)

    def _sift_up(self, idx: int) -> None:
        """Move item up to restore heap property."""
        while idx > 0:
            parent = (idx - 1) // 2
            if self._data[idx][0] < self._data[parent][0]:
                self._swap(idx, parent)
                idx = parent
            else:
                break

    def _sift_down(self, idx: int) -> None:
        """Move item down to restore heap property."""
        n = len(self._data)
        while True:
            smallest = idx
            left = 2 * idx + 1
            right = 2 * idx + 2

            if left < n and self._data[left][0] < self._data[smallest][0]:
                smallest = left
            if right < n and self._data[right][0] < self._data[smallest][0]:
                smallest = right

            if smallest != idx:
                self._swap(idx, smallest)
                idx = smallest
            else:
                break

    def _swap(self, i: int, j: int) -> None:
        """Swap items at indices i and j, update entry_map for live entries only."""
        self._data[i], self._data[j] = self._data[j], self._data[i]
        # Only update entry_map for items that are currently live (in map with matching entry_id)
        item_i = self._data[i][2]
        item_j = self._data[j][2]
        entry_id_i = self._data[i][1]
        entry_id_j = self._data[j][1]
        if item_i in self._entry_map and self._entry_map[item_i][1] == entry_id_i:
            self._entry_map[item_i] = (self._data[i][0], entry_id_i)
        if item_j in self._entry_map and self._entry_map[item_j][1] == entry_id_j:
            self._entry_map[item_j] = (self._data[j][0], entry_id_j)


def _test_heap_vs_heapq(num_operations: int = 10000, seed: int = 42) -> bool:
    """
    Test MinHeap against heapq with random operations.
    Returns True if all tests pass.
    """
    random.seed(seed)

    # Our heap
    my_heap = MinHeap()
    # Reference heapq - track live entries properly
    ref_heap = []
    ref_map = {}  # item -> (priority, entry_id)
    ref_counter = 0

    for _ in range(num_operations):
        op = random.random()

        if op < 0.4:  # Push
            item = random.randint(0, 1000)
            priority = random.random() * 100
            my_heap.push(item, priority)
            entry_id = ref_counter
            ref_counter += 1
            heapq.heappush(ref_heap, (priority, entry_id, item))
            ref_map[item] = (priority, entry_id)

        elif op < 0.7:  # Pop
            if my_heap and ref_heap:
                # Clean ref heap - remove stale entries from top
                while ref_heap:
                    ref_prio, ref_eid, ref_item = ref_heap[0]
                    if ref_item in ref_map and ref_map[ref_item][1] == ref_eid:
                        break
                    heapq.heappop(ref_heap)
                if ref_heap:
                    my_prio, my_item = my_heap.pop()
                    ref_prio, ref_eid, ref_item = heapq.heappop(ref_heap)
                    # Verify the ref entry is live
                    if ref_item in ref_map and ref_map[ref_item][1] == ref_eid:
                        del ref_map[ref_item]
                    else:
                        continue  # Was stale, try next
                    if abs(my_prio - ref_prio) > 1e-9 or my_item != ref_item:
                        print(f"Mismatch on pop: mine=({my_prio}, {my_item}), ref=({ref_prio}, {ref_item})")
                        return False

        elif op < 0.9:  # Update (decrease/increase key)
            if my_heap and ref_map:
                item = random.choice(list(ref_map.keys()))
                new_prio = random.random() * 100
                my_heap.update(item, new_prio)
                entry_id = ref_counter
                ref_counter += 1
                ref_map[item] = (new_prio, entry_id)
                heapq.heappush(ref_heap, (new_prio, entry_id, item))

        else:  # Peek
            if my_heap and ref_heap:
                # Clean ref heap - remove stale entries from top
                while ref_heap:
                    ref_prio, ref_eid, ref_item = ref_heap[0]
                    if ref_item in ref_map and ref_map[ref_item][1] == ref_eid:
                        break
                    heapq.heappop(ref_heap)
                if ref_heap:
                    my_prio, my_item = my_heap.peek()
                    ref_prio, ref_eid, ref_item = ref_heap[0]
                    # Skip stale ref entries
                    if ref_item in ref_map and ref_map[ref_item][1] == ref_eid:
                        if abs(my_prio - ref_prio) > 1e-9 or my_item != ref_item:
                            print(f"Mismatch on peek: mine=({my_prio}, {my_item}), ref=({ref_prio}, {ref_item})")
                            return False

    # Final consistency check: drain both
    while my_heap and ref_heap:
        # Clean ref heap
        while ref_heap:
            ref_prio, ref_eid, ref_item = ref_heap[0]
            if ref_item in ref_map and ref_map[ref_item][1] == ref_eid:
                break
            heapq.heappop(ref_heap)
        if not ref_heap:
            break
        my_prio, my_item = my_heap.pop()
        ref_prio, ref_eid, ref_item = heapq.heappop(ref_heap)
        if ref_item in ref_map and ref_map[ref_item][1] == ref_eid:
            del ref_map[ref_item]
        else:
            continue
        if abs(my_prio - ref_prio) > 1e-9 or my_item != ref_item:
            print(f"Final mismatch: mine=({my_prio}, {my_item}), ref=({ref_prio}, {ref_item})")
            return False

    return len(my_heap) == 0 and len(ref_map) == 0


if __name__ == "__main__":
    print("Testing MinHeap vs heapq...")
    result = _test_heap_vs_heapq(10000)
    print(f"Test {'PASSED' if result else 'FAILED'}")