"""
Sweep resume bound over the TTL expiry index.

An empty sweep used to seek the index from its head every flush, so it
re-walked the point tombstones of every entry an earlier sweep had deleted:
after 100k expirations a sweep that visits nothing took milliseconds instead of
microseconds, until RocksDB compacted the index. The sweep now resumes from the
first index entry it left in place (in-memory, reset on open), and a write that
can add an entry below that bound lowers it again - a late write with an earlier
expiry, or a key refreshed with a shorter TTL.
"""

from datetime import timedelta
from itertools import count

import pytest

from quixstreams.state.metadata import TTL_INDEX_CF_NAME
from quixstreams.state.rocksdb import RocksDBOptions
from quixstreams.state.serialization import int_to_bytes

TTL = timedelta(milliseconds=100)
FAR = timedelta(days=3650)


def _flip(partition, prefix=b"pfx"):
    """First ttl= write flips the (empty) partition into TTL mode."""
    tx = partition.begin()
    tx.set(key="seed", value="s", prefix=prefix, timestamp=1000, ttl=FAR)
    tx.prepare(processed_offsets={"topic": 1})
    tx.flush(changelog_offset=1)
    return partition


_offsets = count(1)


def _write(partition, timestamp, entries, prefix=b"pfx"):
    offset = next(_offsets)
    tx = partition.begin()
    for key, ttl in entries:
        tx.set(key=key, value="v", prefix=prefix, timestamp=timestamp, ttl=ttl)
    tx.prepare(processed_offsets={"topic": offset})
    tx.flush(changelog_offset=offset)
    return tx


def _main_value(partition, key, prefix=b"pfx"):
    serialized = partition.begin()._serialize_key(key=key, prefix=prefix)
    main_cf = partition.get_or_create_column_family("default")
    return main_cf.get(serialized, default=None)


class _RecordingIndex:
    """Wrap the index CF and record the ``from_key`` of every scan."""

    def __init__(self, cf, calls):
        self._cf = cf
        self._calls = calls

    def items(self, from_key=None, **kwargs):
        self._calls.append(from_key)
        return self._cf.items(from_key=from_key, **kwargs)

    def __getattr__(self, name):
        return getattr(self._cf, name)


@pytest.fixture()
def index_calls(partition):
    calls = []
    real = partition.get_or_create_column_family

    def factory(name):
        cf = real(name)
        if name == TTL_INDEX_CF_NAME:
            return _RecordingIndex(cf, calls)
        return cf

    partition.get_or_create_column_family = factory
    return calls


@pytest.fixture()
def partition(store_partition_factory, request):
    options = getattr(request, "param", None)
    with store_partition_factory(options=options) as partition:
        yield partition


@pytest.mark.parametrize(
    "partition",
    [
        pytest.param(None, id="tombstones-on"),
        pytest.param(
            RocksDBOptions(ttl_changelog_tombstones=False), id="tombstones-off"
        ),
    ],
    indirect=True,
)
def test_empty_sweep_resumes_instead_of_rescanning_the_head(partition, index_calls):
    """RED on main: every sweep seeks from b"", so the flush after the index was
    drained re-walks all of its tombstones. GREEN: the seek starts at the first
    entry the earlier sweep left."""
    _flip(partition)
    _write(partition, timestamp=1000, entries=[("expiring", TTL)])
    # Advance past "expiring": this sweep drains it and stops on the far key.
    _write(partition, timestamp=5000, entries=[("later", FAR)])

    index_calls.clear()
    _write(partition, timestamp=5001, entries=[("tick", FAR)])
    # Nothing below the 5001 cutoff is left, so the next sweep seeks there.
    assert index_calls == [int_to_bytes(5001)]


def test_late_write_below_the_resume_bound_is_swept(partition):
    """A key written with an expiry below the bound is still evicted."""
    _flip(partition)
    _write(partition, timestamp=5000, entries=[("later", FAR)])  # bound moves up
    _write(partition, timestamp=1000, entries=[("late", TTL)])  # expiry 1100

    # One sweep resets the bound, the next visits the late entry.
    _write(partition, timestamp=5001, entries=[("tick", FAR)])
    _write(partition, timestamp=5002, entries=[("tick", FAR)])
    assert _main_value(partition, "late") is None


def test_refresh_with_shorter_ttl_below_the_bound_is_swept(partition):
    """A key refreshed to an earlier expiry than the bound is still evicted."""
    _flip(partition)
    _write(partition, timestamp=1000, entries=[("k", FAR)])  # expiry 1000+FAR
    _write(partition, timestamp=1000, entries=[("tick", FAR)])  # bound = k's key
    _write(partition, timestamp=1000, entries=[("k", TTL)])  # refreshed to 1100

    _write(partition, timestamp=1100, entries=[("tick", FAR)])
    _write(partition, timestamp=1101, entries=[("tick", FAR)])
    assert _main_value(partition, "k") is None


def test_budget_stopped_sweep_resumes_where_it_stopped(
    store_partition_factory, changelog_producer_mock
):
    """A sweep stopped by the visit budget continues from its last entry."""
    with store_partition_factory(
        options=RocksDBOptions(max_evictions_per_flush=2)
    ) as partition:
        calls = []
        real = partition.get_or_create_column_family

        def factory(name):
            cf = real(name)
            if name == TTL_INDEX_CF_NAME:
                return _RecordingIndex(cf, calls)
            return cf

        partition.get_or_create_column_family = factory
        _flip(partition)
        _write(partition, timestamp=1000, entries=[(f"k{i}", TTL) for i in range(5)])

        _write(partition, timestamp=5000, entries=[("advance", FAR)])
        first_resume = calls[-1]
        _write(partition, timestamp=5001, entries=[("advance2", FAR)])
        assert first_resume is not None
        assert calls[-1] > first_resume

        # The rest is drained by later sweeps.
        for ts in (5002, 5003, 5004, 5005):
            _write(partition, timestamp=ts, entries=[("tick", FAR)])
        for i in range(5):
            assert _main_value(partition, f"k{i}") is None


def test_aborted_checkpoint_keeps_the_resume_bound(partition, index_calls):
    """A sweep whose deletes are never committed must not advance the bound."""
    _flip(partition)
    _write(partition, timestamp=1000, entries=[("k", TTL)])

    resume_before = partition._ttl_sweep_resume_from
    aborted = partition.begin()
    aborted.set(key="advance", value="t", prefix=b"pfx", timestamp=5000, ttl=FAR)
    aborted.prepare(processed_offsets={"topic": 2})
    # No flush: the transaction is dropped, its sweep deletes with it.
    del aborted

    index_calls.clear()
    _write(partition, timestamp=5001, entries=[("advance2", FAR)])
    # The uncommitted deletes are still there, so the sweep restarts where the
    # last committed one stopped, not at the aborted sweep's bound.
    assert index_calls == [resume_before]
    assert _main_value(partition, "k") is None


def test_reopen_resets_the_resume_bound(store_partition_factory):
    """The bound is in-memory only: a reopened store starts from the head."""
    with store_partition_factory() as partition:
        _flip(partition)
        _write(partition, timestamp=5000, entries=[("later", FAR)])
        assert partition._ttl_sweep_resume_from > b""
        path = partition.path

    with store_partition_factory() as reopened:
        assert reopened.path == path
        assert reopened._ttl_sweep_resume_from == b""
