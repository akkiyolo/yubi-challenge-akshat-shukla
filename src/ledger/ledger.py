"""Append-only event log plus the account states derived from it.

There is no API to modify or delete an event: `append` is the only write. Replaying the
log (optionally after a JSONL round trip) rebuilds every account bit-for-bit.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from src.ledger.events import Event, event_from_dict, event_to_dict
from src.ledger.state import AccountState, apply_event


class Ledger:
    def __init__(self, account_ids: Sequence[str], asset_ids: Sequence[str]) -> None:
        self._asset_ids = tuple(asset_ids)
        self._asset_index = {a: i for i, a in enumerate(self._asset_ids)}
        self._events: list[Event] = []
        self._states: dict[str, AccountState] = {
            acc: AccountState(acc, len(self._asset_ids)) for acc in account_ids
        }

    @property
    def asset_ids(self) -> tuple[str, ...]:
        return self._asset_ids

    @property
    def asset_index(self) -> dict[str, int]:
        return dict(self._asset_index)

    def append(self, ev: Event) -> None:
        if ev.account_id not in self._states:
            raise KeyError(f"unknown account {ev.account_id}")
        self._events.append(ev)
        apply_event(self._states[ev.account_id], ev, self._asset_index)

    def extend(self, evs: Iterable[Event]) -> None:
        for ev in evs:
            self.append(ev)

    def state(self, account_id: str) -> AccountState:
        """The live state. Callers outside the ledger/executor must treat it as read-only."""
        return self._states[account_id]

    @property
    def account_ids(self) -> tuple[str, ...]:
        return tuple(self._states)

    def __len__(self) -> int:
        return len(self._events)

    def events(self, start: int = 0) -> Sequence[Event]:
        """Events from index `start` on, as an immutable tuple."""
        return tuple(self._events[start:])

    def __iter__(self) -> Iterator[Event]:
        return iter(tuple(self._events))

    def write_jsonl(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8", newline="\n") as fh:
            for ev in self._events:
                fh.write(json.dumps(event_to_dict(ev), sort_keys=True))
                fh.write("\n")


def read_jsonl(path: str | Path) -> list[Event]:
    with Path(path).open(encoding="utf-8") as fh:
        return [event_from_dict(json.loads(line)) for line in fh if line.strip()]


def replay(
    events: Iterable[Event], account_ids: Sequence[str], asset_ids: Sequence[str]
) -> dict[str, AccountState]:
    """Rebuild every account from scratch using only the event stream."""
    fresh = Ledger(account_ids, asset_ids)
    fresh.extend(events)
    return {acc: fresh.state(acc) for acc in account_ids}
