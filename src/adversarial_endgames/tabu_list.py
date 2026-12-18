"""Fixed-tenure tabu list used by the tabu-search baselines of every game."""

from collections import deque


class TabuList:
    """The `tenure` most recently visited positions, identified by key(position).

    A deque keeps the visiting order (front = oldest) and a set gives O(1)
    membership tests. Re-adding a position already on the list does not
    refresh its tenure.
    """

    def __init__(self, tenure, key):
        self.tenure = tenure
        self.key = key
        self._order = deque()
        self._members = set()

    def add(self, position):
        key = self.key(position)
        if key in self._members:
            return
        self._order.append(key)
        self._members.add(key)
        while len(self._order) > self.tenure:
            self._members.discard(self._order.popleft())

    def is_tabu(self, position):
        return self.key(position) in self._members

    def __len__(self):
        return len(self._members)

    def checkpoint_state(self):
        """The list's contents under the checkpoint keys used since the first tabu runs."""
        return {"tabu_deque": list(self._order), "tabu_set": self._members}

    @classmethod
    def from_checkpoint(cls, tenure, key, checkpoint):
        tabu = cls(tenure, key)
        tabu._order = deque(checkpoint["tabu_deque"])
        tabu._members = checkpoint["tabu_set"]
        return tabu
