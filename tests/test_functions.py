"""Unit tests for Functions.py and Datasources.py.

The tests only check that the program works. They do not change the program code.
No internet is needed: every download is replaced by small fake tables.
Interactive input (input()) and plot windows (plt.show()) are replaced as well.

Run from the project folder:
    python -m unittest discover tests -v
or, if pytest is installed:
    python -m pytest tests -v
"""
import datetime
import io
import os
import sys
import unittest
from unittest import mock

import matplotlib
matplotlib.use("Agg")   # no plot windows during the tests

import numpy as np
import pandas as pd

# The project files are one folder above this test file.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import Functions as F            # noqa: E402
import Datasources as D          # noqa: E402

CURRENT_YEAR = datetime.date.today().year

MAX_COL = "temperature_2m_max (°C)"
MIN_COL = "temperature_2m_min (°C)"
MEAN_COL = "temperature_mean (°C)"


# ---------------------------------------------------------------------------
# Fake data, in the same format as the real downloads
# ---------------------------------------------------------------------------

def fake_gas_csv(first_year=2000, last_year=2005):
    """Text that looks like a NOAA monthly mean file (comment lines start with #)."""
    lines = ["# NOAA fake file for tests", "# another comment line",
             "year,month,decimal,average,average_unc,trend,trend_unc"]
    for year in range(first_year, last_year + 1):
        for month in range(1, 13):
            value = 370 + 2 * (year - first_year) + month / 100   # rises 2 ppm per year
            lines.append(f"{year},{month},{year + month / 12:.3f},{value:.2f},0.1,{value:.2f},0.1")
    return "\n".join(lines) + "\n"


def fake_temperature_csv(first_year=2000, last_year=2005):
    """Text that looks like an Open-Meteo CSV file (2 info lines, 1 empty line, then the table)."""
    lines = ["latitude,longitude,elevation,utc_offset_seconds,timezone,timezone_abbreviation",
             "48.2,16.37,190.0,3600,Europe/Vienna,GMT+1",
             "",
             f"time,{MAX_COL},{MIN_COL}"]
    for year in range(first_year, last_year + 1):
        for day in pd.date_range(f"{year}-01-01", f"{year}-01-10"):
            maximum = 10 + 0.5 * (year - first_year)   # warms 0.5 °C per year
            minimum = maximum - 8
            lines.append(f"{day.date()},{maximum},{minimum}")
    return "\n".join(lines) + "\n"


ORIGINAL_READ_CSV = pd.read_csv


def fake_read_csv(link, *args, **kwargs):
    """Replacement for pd.read_csv: return the fake text instead of downloading."""
    if "noaa" in str(link):
        return ORIGINAL_READ_CSV(io.StringIO(fake_gas_csv()), *args, **kwargs)
    if "open-meteo" in str(link):
        return ORIGINAL_READ_CSV(io.StringIO(fake_temperature_csv()), *args, **kwargs)
    raise OSError("unexpected download in a test: " + str(link))


def make_merged_table(years, temperatures, gases):
    return pd.DataFrame({"year": years, "temperature": temperatures, "gas": gases})


# ---------------------------------------------------------------------------
# Datasources.py
# ---------------------------------------------------------------------------

class TestDatasources(unittest.TestCase):

    def test_gas_sources_have_noaa_link_and_unit(self):
        self.assertEqual(set(D.source_gas_concentrations), {"CO2", "CH4", "N2O", "SF6"})
        for gas, (link, unit) in D.source_gas_concentrations.items():
            self.assertTrue(link.startswith("https://gml.noaa.gov/"), gas)
            self.assertTrue(link.endswith(".csv"), gas)
            self.assertIn(unit, {"ppm", "ppb", "ppt"})

    def test_cities_have_valid_coordinates_in_austria(self):
        self.assertGreater(len(D.cities), 0)
        for city, (latitude, longitude) in D.cities.items():
            self.assertTrue(46 <= latitude <= 49.1, city)
            self.assertTrue(9.5 <= longitude <= 17.2, city)

    def test_current_year(self):
        self.assertEqual(D.current_year, CURRENT_YEAR)

    def test_temperature_options_point_to_used_columns(self):
        self.assertEqual(set(D.temperature_options.values()), {MAX_COL, MIN_COL, MEAN_COL})


# ---------------------------------------------------------------------------
# Downloads (mocked)
# ---------------------------------------------------------------------------

class TestLoadGasData(unittest.TestCase):

    def test_reads_noaa_format_and_skips_comments(self):
        with mock.patch.object(F.pd, "read_csv", side_effect=fake_read_csv):
            data = F.load_gas_data(D.source_gas_concentrations["CO2"][0])
        self.assertIsNotNone(data)
        self.assertIn("year", data.columns)
        self.assertIn("average", data.columns)
        self.assertEqual(len(data), 6 * 12)

    def test_passes_link_and_comment_sign(self):
        with mock.patch.object(F.pd, "read_csv", return_value=pd.DataFrame()) as read_csv:
            F.load_gas_data("https://example.org/file.csv")
        read_csv.assert_called_once_with("https://example.org/file.csv", comment="#")

    def test_returns_none_when_download_fails(self):
        with mock.patch.object(F.pd, "read_csv", side_effect=OSError("no internet")), \
                mock.patch("builtins.print"):
            self.assertIsNone(F.load_gas_data("https://example.org/file.csv"))


class TestLoadTemperature(unittest.TestCase):

    def test_reads_open_meteo_format(self):
        with mock.patch.object(F.pd, "read_csv", side_effect=fake_read_csv):
            data = F.load_temperature(48.21, 16.37, "2000-01-01", "2005-12-31")
        self.assertIsNotNone(data)
        self.assertEqual(list(data.columns), ["time", MAX_COL, MIN_COL])
        self.assertEqual(len(data), 6 * 10)

    def test_url_contains_all_parameters(self):
        with mock.patch.object(F.pd, "read_csv", return_value=pd.DataFrame()) as read_csv:
            F.load_temperature(47.07, 15.44, "1990-01-01", "2020-06-30")
        url = read_csv.call_args.args[0]
        self.assertTrue(url.startswith("https://archive-api.open-meteo.com/v1/archive?"))
        for part in ["latitude=47.07", "longitude=15.44", "start_date=1990-01-01",
                     "end_date=2020-06-30", "temperature_2m_max", "temperature_2m_min", "format=csv"]:
            self.assertIn(part, url)
        self.assertEqual(read_csv.call_args.kwargs.get("skiprows"), 2)

    def test_returns_none_when_download_fails(self):
        with mock.patch.object(F.pd, "read_csv", side_effect=OSError("no internet")), \
                mock.patch("builtins.print"):
            self.assertIsNone(F.load_temperature(48.21, 16.37, "2000-01-01", "2005-12-31"))


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

class TestAdjustTheDate(unittest.TestCase):

    def test_creates_year_column_from_date(self):
        data = pd.DataFrame({"time": ["1999-12-31", "2000-01-01", "2021-07-15"]})
        result = F.adjust_the_date(data, "time")
        self.assertEqual(list(result["year"]), [1999, 2000, 2021])

    def test_keeps_existing_year_column(self):
        data = pd.DataFrame({"year": [2001, 2002], "month": [1, 2]})
        result = F.adjust_the_date(data, "does_not_matter")
        self.assertEqual(list(result["year"]), [2001, 2002])
        self.assertEqual(list(result.columns), ["year", "month"])

    def test_returns_none_for_bad_dates(self):
        data = pd.DataFrame({"time": ["not a date", "also not"]})
        with mock.patch("builtins.print"):
            self.assertIsNone(F.adjust_the_date(data, "time"))

    def test_returns_none_for_missing_column(self):
        data = pd.DataFrame({"time": ["2000-01-01"]})
        with mock.patch("builtins.print"):
            self.assertIsNone(F.adjust_the_date(data, "date"))


class TestAddDailyMean(unittest.TestCase):

    def test_mean_of_max_and_min(self):
        data = pd.DataFrame({MAX_COL: [10.0, 20.0, -2.0], MIN_COL: [0.0, 10.0, -6.0]})
        result = F.add_daily_mean(data)
        self.assertEqual(list(result[MEAN_COL]), [5.0, 15.0, -4.0])

    def test_returns_none_without_temperature_columns(self):
        with mock.patch("builtins.print"):
            self.assertIsNone(F.add_daily_mean(pd.DataFrame({"x": [1]})))


class TestAnnualAverage(unittest.TestCase):

    def test_one_row_per_year_with_mean(self):
        data = pd.DataFrame({"year": [2000, 2000, 2001, 2001, 2001],
                             "value": [1.0, 3.0, 10.0, 20.0, 30.0]})
        result = F.annual_average(data, "value")
        self.assertEqual(list(result.columns), ["year", "value"])
        self.assertEqual(list(result["year"]), [2000, 2001])
        self.assertEqual(list(result["value"]), [2.0, 20.0])

    def test_ignores_missing_values(self):
        data = pd.DataFrame({"year": [2000, 2000, 2000], "value": [1.0, np.nan, 3.0]})
        self.assertEqual(F.annual_average(data, "value")["value"].iloc[0], 2.0)


class TestMergeTables(unittest.TestCase):

    def test_keeps_only_common_years_and_renames(self):
        temperature = pd.DataFrame({"year": [2000, 2001, 2002], MEAN_COL: [8.0, 8.5, 9.0]})
        gas = pd.DataFrame({"year": [2001, 2002, 2003], "average": [371.0, 373.0, 375.0]})
        result = F.merge_tables(temperature, MEAN_COL, gas)
        self.assertEqual(list(result.columns), ["year", "temperature", "gas"])
        self.assertEqual(list(result["year"]), [2001, 2002])
        self.assertEqual(list(result["temperature"]), [8.5, 9.0])
        self.assertEqual(list(result["gas"]), [371.0, 373.0])

    def test_removes_rows_with_missing_values(self):
        temperature = pd.DataFrame({"year": [2000, 2001], MEAN_COL: [8.0, np.nan]})
        gas = pd.DataFrame({"year": [2000, 2001], "average": [370.0, 371.0]})
        result = F.merge_tables(temperature, MEAN_COL, gas)
        self.assertEqual(list(result["year"]), [2000])

    def test_returns_none_without_year_column(self):
        temperature = pd.DataFrame({"jahr": [2000], MEAN_COL: [8.0]})
        gas = pd.DataFrame({"year": [2000], "average": [370.0]})
        with mock.patch("builtins.print"):
            self.assertIsNone(F.merge_tables(temperature, MEAN_COL, gas))


class TestRemoveCurrentYear(unittest.TestCase):

    def test_current_year_is_removed(self):
        data = pd.DataFrame({"year": [CURRENT_YEAR - 2, CURRENT_YEAR - 1, CURRENT_YEAR]})
        result = F.remove_current_year(data)
        self.assertEqual(list(result["year"]), [CURRENT_YEAR - 2, CURRENT_YEAR - 1])

    def test_returns_none_for_none(self):
        with mock.patch("builtins.print"):
            self.assertIsNone(F.remove_current_year(None))


class TestCheckTable(unittest.TestCase):

    def setUp(self):
        patcher = mock.patch("builtins.print")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_good_table(self):
        self.assertTrue(F.check_table(make_merged_table([2000, 2001], [8.0, 8.5], [370.0, 372.0])))

    def test_none(self):
        self.assertFalse(F.check_table(None))

    def test_empty_table(self):
        self.assertFalse(F.check_table(make_merged_table([], [], [])))

    def test_missing_column(self):
        self.assertFalse(F.check_table(pd.DataFrame({"year": [2000], "temperature": [8.0]})))

    def test_column_with_text(self):
        self.assertFalse(F.check_table(make_merged_table([2000, 2001], [8.0, "warm"], [370.0, 372.0])))


class TestStartYearMessage(unittest.TestCase):

    def test_message_when_data_starts_later(self):
        data = pd.DataFrame({"year": [1995, 1996, 1997]})
        message = F.start_year_message(1990, data)
        self.assertIn("1990-1994", message)
        self.assertIn("(1995)", message)

    def test_empty_when_data_starts_in_time(self):
        data = pd.DataFrame({"year": [1990, 1991]})
        self.assertEqual(F.start_year_message(1990, data), "")
        self.assertEqual(F.start_year_message(1995, data), "")


class TestPrepareData(unittest.TestCase):
    """The whole data preparation with fake downloads."""

    def run_prepare(self, temperature_column):
        with mock.patch.object(F.pd, "read_csv", side_effect=fake_read_csv), \
                mock.patch("builtins.print"):
            return F.prepare_data(D.source_gas_concentrations["CO2"][0], 48.21, 16.37,
                                  "2000-01-01", "2005-12-31", temperature_column)

    def test_result_table(self):
        data = self.run_prepare(MEAN_COL)
        self.assertIsNotNone(data)
        self.assertEqual(list(data.columns), ["year", "temperature", "gas"])
        self.assertEqual(list(data["year"]), list(range(2000, 2006)))
        # fake temperature: max = 10 + 0.5 * (year - 2000), min = max - 8, so mean = max - 4
        np.testing.assert_allclose(data["temperature"], [6 + 0.5 * i for i in range(6)])
        # fake gas: 370 + 2 * (year - 2000) + month / 100, mean of month/100 = 0.065
        np.testing.assert_allclose(data["gas"], [370.065 + 2 * i for i in range(6)])

    def test_every_temperature_option_works(self):
        expected_first = {MAX_COL: 10.0, MIN_COL: 2.0, MEAN_COL: 6.0}
        for column in D.temperature_options.values():
            with self.subTest(column=column):
                data = self.run_prepare(column)
                self.assertIsNotNone(data)
                self.assertAlmostEqual(data["temperature"].iloc[0], expected_first[column])

    def test_none_when_download_fails(self):
        with mock.patch.object(F.pd, "read_csv", side_effect=OSError("no internet")), \
                mock.patch("builtins.print"):
            self.assertIsNone(F.prepare_data("https://gml.noaa.gov/x.csv", 48.21, 16.37,
                                             "2000-01-01", "2005-12-31", MEAN_COL))

    def test_none_for_unknown_temperature_column(self):
        self.assertIsNone(self.run_prepare("no such column"))


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

class TestCalculate(unittest.TestCase):

    def test_slope_of_exact_line(self):
        x = np.arange(2000, 2020)
        self.assertAlmostEqual(F.calculate(x, 0.03 * x + 5, "trend"), 0.03)

    def test_negative_slope(self):
        x = np.arange(10)
        self.assertAlmostEqual(F.calculate(x, -2 * x, "trend"), -2.0)

    def test_correlation(self):
        x = np.arange(10, dtype=float)
        self.assertAlmostEqual(F.calculate(x, 3 * x + 1, "correlation"), 1.0)
        self.assertAlmostEqual(F.calculate(x, -x, "correlation"), -1.0)

    def test_works_with_pandas_columns(self):
        data = make_merged_table([2000, 2001, 2002], [1.0, 2.0, 3.0], [5.0, 4.0, 3.0])
        self.assertAlmostEqual(F.calculate(data["year"], data["temperature"], "trend"), 1.0)


class TestRemoveTrend(unittest.TestCase):

    def test_exact_line_gives_zero_deviations(self):
        x = np.arange(2000, 2010)
        np.testing.assert_allclose(F.remove_trend(x, 0.5 * x - 3), np.zeros(10), atol=1e-8)

    def test_deviations_have_no_trend_left(self):
        rng = np.random.default_rng(1)
        x = np.arange(30)
        y = 0.2 * x + rng.normal(0, 1, 30)
        deviations = F.remove_trend(x, y)
        self.assertEqual(len(deviations), 30)
        self.assertAlmostEqual(np.mean(deviations), 0.0, places=8)
        self.assertAlmostEqual(np.polyfit(x, deviations, 1)[0], 0.0, places=8)

    def test_returns_none_for_bad_input(self):
        with mock.patch("builtins.print"):
            self.assertIsNone(F.remove_trend([1, 2, 3], ["a", "b", "c"]))


class TestPermutationTest(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)   # the shuffles are random, the seed makes the test repeatable

    def test_clear_trend_gives_small_p_value(self):
        rng = np.random.default_rng(0)
        x = np.arange(1990, 2024)
        y = 0.05 * x + rng.normal(0, 0.3, len(x))
        real, p_value, shuffled = F.permutation_test(x, y, "trend", 1000)
        self.assertAlmostEqual(real, np.polyfit(x, y, 1)[0])
        self.assertLess(p_value, 0.01)

    def test_pure_noise_gives_large_p_value(self):
        rng = np.random.default_rng(3)
        x = np.arange(1990, 2024)
        y = rng.normal(0, 1, len(x))
        real, p_value, shuffled = F.permutation_test(x, y, "trend", 1000)
        self.assertGreater(p_value, 0.05)

    def test_clear_correlation_gives_small_p_value(self):
        rng = np.random.default_rng(5)
        gas = np.linspace(340, 420, 30)
        temperature = 0.02 * gas + rng.normal(0, 0.2, 30)
        real, p_value, shuffled = F.permutation_test(gas, temperature, "correlation", 1000)
        self.assertGreater(real, 0.8)
        self.assertLess(p_value, 0.01)

    def test_falling_trend_also_counts(self):
        x = np.arange(30)
        y = -x + np.random.normal(0, 0.5, 30)
        real, p_value, shuffled = F.permutation_test(x, y, "trend", 500)
        self.assertLess(real, 0)
        self.assertLess(p_value, 0.01)

    def test_output_size_and_p_value_range(self):
        x = np.arange(10)
        y = np.random.normal(0, 1, 10)
        real, p_value, shuffled = F.permutation_test(x, y, "trend", 250)
        self.assertEqual(len(shuffled), 250)
        self.assertTrue(0 <= p_value <= 1)
        expected = sum(abs(s) >= abs(real) for s in shuffled) / 250
        self.assertAlmostEqual(p_value, expected)

    def test_does_not_change_input(self):
        x = np.arange(10)
        y = np.arange(10, dtype=float) ** 2
        y_before = y.copy()
        F.permutation_test(x, y, "trend", 50)
        np.testing.assert_array_equal(y, y_before)

    def test_same_seed_same_result(self):
        x = np.arange(20)
        y = np.random.default_rng(7).normal(0, 1, 20)
        np.random.seed(123)
        first = F.permutation_test(x, y, "trend", 200)
        np.random.seed(123)
        second = F.permutation_test(x, y, "trend", 200)
        self.assertEqual(first[1], second[1])
        self.assertEqual(first[2], second[2])

    def test_works_with_pandas_columns(self):
        data = make_merged_table(list(range(2000, 2020)), [8 + 0.1 * i for i in range(20)],
                                 [370 + 2 * i for i in range(20)])
        real, p_value, shuffled = F.permutation_test(data["year"], data["temperature"], "trend", 200)
        self.assertAlmostEqual(real, 0.1)
        self.assertEqual(p_value, 0.0)

    def test_too_few_years(self):
        with mock.patch("builtins.print"):
            self.assertEqual(F.permutation_test([2000, 2001], [1.0, 2.0], "trend", 100),
                             (None, None, None))

    def test_bad_values_return_none(self):
        with mock.patch("builtins.print"):
            self.assertEqual(F.permutation_test([1, 2, 3], ["a", "b", "c"], "trend", 10),
                             (None, None, None))


class TestDescribeTestResult(unittest.TestCase):

    def test_no_result(self):
        self.assertEqual(F.describe_test_result("Trend", None, None, 1000), "Trend: no result.")

    def test_significant(self):
        text = F.describe_test_result("Trend", 0.04321, 0.012, 1000)
        self.assertIn("Trend: 0.0432", text)
        self.assertIn("p-value: 0.0120", text)
        self.assertIn("unlikely to be chance", text)

    def test_not_significant(self):
        text = F.describe_test_result("Trend", 0.001, 0.4, 1000)
        self.assertIn("could be chance", text)

    def test_p_value_zero(self):
        text = F.describe_test_result("Trend", 0.05, 0.0, 10000)
        self.assertIn("below 0.0001", text)
        self.assertIn("unlikely to be chance", text)

    def test_border_0_05_is_not_significant(self):
        self.assertIn("could be chance", F.describe_test_result("Trend", 0.1, 0.05, 1000))

    def test_print_test_result_prints_same_text(self):
        with mock.patch("builtins.print") as fake_print:
            F.print_test_result("Trend", 0.04321, 0.012, 1000)
        printed = fake_print.call_args.args[0]
        self.assertEqual(printed, "\n" + F.describe_test_result("Trend", 0.04321, 0.012, 1000))


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------

class TestMonteCarloFuture(unittest.TestCase):

    def setUp(self):
        np.random.seed(0)
        rng = np.random.default_rng(11)
        self.years = np.arange(1990, 2025)
        self.temperatures = 9 + 0.04 * (self.years - 1990) + rng.normal(0, 0.4, len(self.years))

    def test_output_shape(self):
        future_years, simulations = F.monte_carlo_future(self.years, self.temperatures, 2050, 200)
        self.assertEqual(future_years, list(range(2025, 2051)))
        self.assertEqual(np.array(simulations).shape, (200, 26))

    def test_works_with_pandas_columns(self):
        data = make_merged_table(self.years, self.temperatures, np.zeros(len(self.years)))
        future_years, simulations = F.monte_carlo_future(data["year"], data["temperature"], 2030, 50)
        self.assertEqual(future_years, list(range(2025, 2031)))
        self.assertEqual(np.array(simulations).shape, (50, 6))

    def test_exact_line_continues_the_line(self):
        # without noise every simulation must lie exactly on the line
        temperatures = 9 + 0.04 * (self.years - 1990)
        future_years, simulations = F.monte_carlo_future(self.years, temperatures, 2040, 30)
        expected = [9 + 0.04 * (year - 1990) for year in future_years]
        for simulation in simulations:
            np.testing.assert_allclose(simulation, expected, atol=1e-6)

    def test_rising_trend_continues_on_average(self):
        future_years, simulations = F.monte_carlo_future(self.years, self.temperatures, 2060, 500)
        medians = np.median(np.array(simulations), axis=0)
        self.assertGreater(medians[-1], medians[0])
        slope = np.polyfit(self.years, self.temperatures, 1)[0]
        self.assertAlmostEqual(np.polyfit(future_years, medians, 1)[0], slope, delta=0.02)

    def test_same_seed_same_result(self):
        np.random.seed(5)
        first = F.monte_carlo_future(self.years, self.temperatures, 2030, 20)
        np.random.seed(5)
        second = F.monte_carlo_future(self.years, self.temperatures, 2030, 20)
        self.assertEqual(first, second)

    def test_end_year_not_in_future_gives_no_years(self):
        future_years, simulations = F.monte_carlo_future(self.years, self.temperatures, 2024, 10)
        self.assertEqual(future_years, [])
        self.assertEqual(simulations, [[]] * 10)

    def test_bad_values_return_none(self):
        with mock.patch("builtins.print"):
            self.assertEqual(F.monte_carlo_future([1, 2, 3], ["a", "b", "c"], 10, 5), (None, None))


class TestSummarizeSimulations(unittest.TestCase):

    def test_median_and_percentiles(self):
        # 101 simulations, values 0..100 in every year
        simulations = [[value, value + 10] for value in range(101)]
        summary = F.summarize_simulations([2030, 2031], simulations)
        self.assertEqual(list(summary.columns), ["year", "median", "lower (5 %)", "upper (95 %)"])
        self.assertEqual(list(summary["year"]), [2030, 2031])
        self.assertEqual(list(summary["median"]), [50.0, 60.0])
        self.assertEqual(list(summary["lower (5 %)"]), [5.0, 15.0])
        self.assertEqual(list(summary["upper (95 %)"]), [95.0, 105.0])

    def test_with_monte_carlo_output(self):
        np.random.seed(1)
        years = np.arange(2000, 2025)
        temperatures = 10 + 0.05 * (years - 2000) + np.random.normal(0, 0.5, len(years))
        future_years, simulations = F.monte_carlo_future(years, temperatures, 2035, 300)
        summary = F.summarize_simulations(future_years, simulations)
        self.assertEqual(len(summary), 11)
        self.assertTrue((summary["lower (5 %)"] <= summary["median"]).all())
        self.assertTrue((summary["median"] <= summary["upper (95 %)"]).all())

    def test_wrong_number_of_years_returns_none(self):
        with mock.patch("builtins.print"):
            self.assertIsNone(F.summarize_simulations([2030, 2031, 2032], [[1, 2], [3, 4]]))


# ---------------------------------------------------------------------------
# Interactive functions (input() is replaced)
# ---------------------------------------------------------------------------

class TestInteractiveFunctions(unittest.TestCase):

    def setUp(self):
        patcher = mock.patch("builtins.print")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_select_from_dictionary(self):
        with mock.patch("builtins.input", side_effect=["2"]):
            self.assertEqual(F.select_from_dictionary(D.source_gas_concentrations), "CH4")

    def test_select_from_dictionary_asks_again_after_wrong_input(self):
        with mock.patch("builtins.input", side_effect=["abc", "0", "99", "1"]) as fake_input:
            self.assertEqual(F.select_from_dictionary(D.cities), "Vienna")
        self.assertEqual(fake_input.call_count, 4)

    def test_ask_dates(self):
        with mock.patch("builtins.input", side_effect=["2000"]):
            start_date, end_date = F.ask_dates()
        self.assertEqual(start_date, "2000-01-01")
        self.assertEqual(end_date, str(datetime.date.today()))

    def test_ask_dates_asks_again_after_wrong_year(self):
        with mock.patch("builtins.input", side_effect=["1979", str(CURRENT_YEAR + 1), "x", "1980"]) as fake_input:
            start_date, _ = F.ask_dates()
        self.assertEqual(start_date, "1980-01-01")
        self.assertEqual(fake_input.call_count, 4)

    def test_ask_end_year(self):
        with mock.patch("builtins.input", side_effect=["2024", "2101", "x", "2050"]) as fake_input:
            self.assertEqual(F.ask_end_year(2024), 2050)
        self.assertEqual(fake_input.call_count, 4)

    def test_ask_end_year_accepts_limits(self):
        with mock.patch("builtins.input", side_effect=["2025"]):
            self.assertEqual(F.ask_end_year(2024), 2025)
        with mock.patch("builtins.input", side_effect=["2100"]):
            self.assertEqual(F.ask_end_year(2024), 2100)


# ---------------------------------------------------------------------------
# Plots (plt.show() is replaced, so no window opens)
# ---------------------------------------------------------------------------

class TestPlots(unittest.TestCase):

    def tearDown(self):
        F.plt.close("all")

    def test_plot_permutation_test(self):
        with mock.patch.object(F.plt, "show") as show, mock.patch("builtins.print") as fake_print:
            F.plot_permutation_test(np.random.normal(0, 1, 100), 2.5, "Title", "Slope")
        show.assert_called_once()
        fake_print.assert_not_called()   # print is only used for errors
        axes = F.plt.gca()
        self.assertEqual(axes.get_title(), "Title")
        self.assertEqual(axes.get_xlabel(), "Slope")

    def test_plot_future(self):
        years = np.arange(2000, 2025)
        temperatures = 10 + 0.05 * (years - 2000)
        summary = pd.DataFrame({"year": [2025, 2026], "median": [11.3, 11.4],
                                "lower (5 %)": [10.5, 10.6], "upper (95 %)": [12.0, 12.1]})
        with mock.patch.object(F.plt, "show") as show, mock.patch("builtins.print") as fake_print:
            F.plot_future(years, temperatures, summary, "Future")
        show.assert_called_once()
        fake_print.assert_not_called()
        self.assertEqual(F.plt.gca().get_title(), "Future")


if __name__ == "__main__":
    unittest.main()
