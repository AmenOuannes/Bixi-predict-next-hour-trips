import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bixi_prediction.reporting.svg_data import read_chart


class ReadChartTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "chart.svg"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_reads_bar_heights_and_tick_labels(self):
        figure, axis = plt.subplots()
        axis.bar([0, 1, 2], [1.25, 0.5, 2.0])
        axis.axhline(1.6)
        axis.set_xticks([0, 1, 2], ["a", "b", "c"])
        axis.set_title("Bars")
        figure.savefig(self.path, format="svg")
        plt.close(figure)

        (chart,) = read_chart(self.path)

        self.assertEqual(chart.title, "Bars")
        self.assertEqual([label for _, label in chart.xticks], ["a", "b", "c"])
        heights = [bar["height"] for bar in sorted(chart.bars, key=lambda bar: bar["x"])]
        for height, expected in zip(heights, [1.25, 0.5, 2.0]):
            self.assertAlmostEqual(height, expected, places=4)
        self.assertAlmostEqual(chart.hlines[0]["value"], 1.6, places=4)

    def test_reads_line_values(self):
        figure, axis = plt.subplots()
        axis.plot([1, 2, 3], [0.21, 0.205, 0.207], label="val")
        axis.legend()
        figure.savefig(self.path, format="svg")
        plt.close(figure)

        (chart,) = read_chart(self.path)

        self.assertEqual(chart.legend, ["val"])
        values = [value for _, value in chart.lines[0]["points"]]
        for value, expected in zip(values, [0.21, 0.205, 0.207]):
            self.assertAlmostEqual(value, expected, places=5)


if __name__ == "__main__":
    unittest.main()
