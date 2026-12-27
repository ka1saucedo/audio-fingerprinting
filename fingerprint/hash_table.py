"""A from-scratch hash table (separate chaining) used as a multimap.

The inverted index needs: key (fingerprint hash) -> list of postings
(song_id, offset). Python's dict already does this, but building it by hand
shows where the O(1) average lookup comes from.

Design
  * An array of `capacity` buckets; each bucket is a Python list of
    [key, postings] entries (separate chaining).
  * Bucket index = mix(key) mod capacity. `mix` is a multiplicative
    (Fibonacci / Knuth) hash so that keys that differ only in their low bits
    (our dt field) still spread across buckets.
  * When the load factor (distinct keys / buckets) passes 0.75 we double the
    capacity and rehash every key, which keeps chains short. Doubling makes
    the rehash cost amortized O(1) per insert.
"""

_GOLDEN = 11400714819323198485  # 2^64 / golden ratio, odd
_MASK64 = (1 << 64) - 1


class ChainedHashTable:
    MAX_LOAD = 0.75

    def __init__(self, capacity=1024):
        """O(capacity) time and space."""
        cap = 1
        while cap < capacity:
            cap <<= 1                      # keep capacity a power of two
        self._cap = cap
        self._shift = 64 - cap.bit_length() + 1
        self._buckets = [[] for _ in range(cap)]
        self._size = 0                     # distinct keys
        self._n_values = 0                 # total postings stored

    def _index(self, key):
        """Fibonacci hashing: take the top bits of key * golden (mod 2^64). O(1)."""
        return ((key * _GOLDEN) & _MASK64) >> self._shift

    def append(self, key, value):
        """Add `value` to the posting list of `key`.

        Time:  O(1) average (expected chain length <= load factor), amortized
               over occasional O(n) resizes.  Worst case O(n) if every key
               collides into one bucket.
        Space: O(1) extra per call.
        """
        bucket = self._buckets[self._index(key)]
        for entry in bucket:
            if entry[0] == key:
                entry[1].append(value)
                self._n_values += 1
                return
        bucket.append([key, [value]])
        self._size += 1
        self._n_values += 1
        if self._size > self.MAX_LOAD * self._cap:
            self._resize(self._cap * 2)

    def get(self, key, default=()):
        """Return the posting list for `key` (or `default`). O(1) average, O(n) worst."""
        for entry in self._buckets[self._index(key)]:
            if entry[0] == key:
                return entry[1]
        return default

    def __contains__(self, key):
        return self.get(key, None) is not None

    def __len__(self):
        return self._size

    @property
    def n_values(self):
        return self._n_values

    @property
    def load_factor(self):
        return self._size / self._cap

    def longest_chain(self):
        """Length of the longest bucket - a quick health check. O(capacity)."""
        return max((len(b) for b in self._buckets), default=0)

    def keys(self):
        for bucket in self._buckets:
            for k, _ in bucket:
                yield k

    def _resize(self, new_cap):
        """Rehash every entry into a table twice as big. O(n + new_cap)."""
        old = self._buckets
        self._cap = new_cap
        self._shift = 64 - new_cap.bit_length() + 1
        self._buckets = [[] for _ in range(new_cap)]
        for bucket in old:
            for entry in bucket:
                self._buckets[self._index(entry[0])].append(entry)
