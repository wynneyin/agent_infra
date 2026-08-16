import pytest

from aios.scheduler.cache import PageAllocator


def test_page_allocator_preserves_capacity_across_allocate_and_free() -> None:
    allocator = PageAllocator(num_pages=4, page_size=2)

    slots = allocator.allocate(2)

    assert slots == (0, 2)
    assert allocator.available_size == 4
    allocator.free(slots)
    assert allocator.available_size == 8
    allocator.check_integrity()


def test_page_allocator_allocation_failure_is_atomic() -> None:
    allocator = PageAllocator(num_pages=2, page_size=1)

    with pytest.raises(RuntimeError, match="need 3 pages, have 2"):
        allocator.allocate(3)

    assert allocator.available_size == 2
    assert allocator.allocate(2) == (0, 1)


@pytest.mark.parametrize(
    ("slot", "message"),
    [
        (1, "not aligned"),
        (8, "outside allocator range"),
    ],
)
def test_page_allocator_rejects_invalid_free(slot: int, message: str) -> None:
    allocator = PageAllocator(num_pages=4, page_size=2)

    with pytest.raises(ValueError, match=message):
        allocator.free((slot,))


def test_page_allocator_rejects_duplicate_free_without_partial_change() -> None:
    allocator = PageAllocator(num_pages=2, page_size=1)
    slot = allocator.allocate(1)[0]
    allocator.free((slot,))

    with pytest.raises(ValueError, match="already free"):
        allocator.free((slot,))

    assert allocator.available_size == 2
