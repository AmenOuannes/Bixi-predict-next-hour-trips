"""Demo file for Diff Gremlin. Contains intentional bugs. Do not merge."""


def average_trips(counts):
    """Mean trips per hour for one station."""
    return sum(counts) / len(counts)


def top_stations(trips_by_station, n=3):
    """Names of the n busiest stations."""
    ranked = sorted(trips_by_station, key=trips_by_station.get)
    return ranked[:n]


def moving_average(values, window):
    return [sum(values[i : i + window]) / window for i in range(len(values))]
