"""Atomic progress observations; a snapshot cannot prove process liveness."""

from datetime import datetime, timezone

from .experiment import save


def publish(path, completed, best, state):
    save(path, {
        "completed_trials": completed,
        "best_trial": best["trial"] if best is not None else None,
        "training_ndcg_at_10": best["ndcg"] if best is not None else None,
        "training_recall_at_10": best["recall"] if best is not None else None,
        "state": state,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    })


def observe(snapshot):
    """Add reader-side age and explicitly avoid claiming a writer is alive."""
    # Keep legacy reader behavior for malformed non-object snapshots.
    if not isinstance(snapshot, dict):
        return snapshot
    state = snapshot.get("state")
    if state not in ("running", "finished", "failed"):
        state = "unknown"
    age = None
    timestamp = snapshot.get("updated_at")
    if isinstance(timestamp, str):
        try:
            updated = datetime.fromisoformat(timestamp)
            if updated.tzinfo is not None:
                elapsed = (datetime.now(timezone.utc) - updated).total_seconds()
                if elapsed >= 0:
                    age = round(elapsed, 3)
        except (ValueError, OverflowError):
            pass
    return {
        **snapshot,
        "state": state,
        "age_seconds": age,
        "live": False if state in ("finished", "failed") else None,
    }
