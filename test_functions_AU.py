# Unit tests for Functions.py
# Run from the project folder with:  python -m unittest discover tests -v
#
# The functions that download data or ask for input are not tested here,
# because they need internet or a person typing. All other steps are tested with small made-up tables.
# Some tests print error messages (for example "There is no table.") - this is expected.

import unittest
import datetime
import numpy as np
import pandas as pd
from Functions import (add_daily_mean, annual_average, merge_tables, remove_current_year, check_table,
                       start_year_message, calculate, remove_trend, permutation_test,
                       monte_carlo_future, summarize_simulations)


class TestFunctions(unittest.TestCase):

    # ---------- Step 1: preparing the data ----------

    def test_add_daily_mean(self):
        data = pd.DataFrame({"temperature_2m_max (°C)": [10.0, 20.0],
                             "temperature_2m_min (°C)": [0.0, 10.0]})
        data = add_daily_mean(data)
        self.assertEqual(list(data["temperature_mean (°C)"]), [5.0, 15.0])

    def test_annual_average(self):
        data = pd.DataFrame({"year": [2000, 2000, 2001, 2001],
                             "value": [1.0, 3.0, 10.0, 20.0]})
        result = annual_average(data, "value")
        self.assertEqual(list(result["year"]), [2000, 2001])
        self.assertEqual(list(result["value"]), [2.0, 15.0])

    def test_merge_tables(self):
        temperature = pd.DataFrame({"year": [2000, 2001, 2002], "temperature_mean (°C)": [8.0, 8.5, 9.0]})
        gas = pd.DataFrame({"year": [2001, 2002, 2003], "average": [371.0, 373.0, 375.0]})
        result = merge_tables(temperature, "temperature_mean (°C)", gas)
        # only 2001 and 2002 are in both tables
        self.assertEqual(list(result["year"]), [2001, 2002])
        self.assertEqual(list(result["temperature"]), [8.5, 9.0])
        self.assertEqual(list(result["gas"]), [371.0, 373.0])

    def test_remove_current_year(self):
        current_year = datetime.date.today().year
        data = pd.DataFrame({"year": [current_year - 1, current_year]})
        result = remove_current_year(data)
        self.assertEqual(list(result["year"]), [current_year - 1])

    def test_check_table_good(self):
        data = pd.DataFrame({"year": [2000, 2001], "temperature": [8.0, 8.5], "gas": [370.0, 372.0]})
        self.assertTrue(check_table(data))

    def test_check_table_bad(self):
        no_gas_column = pd.DataFrame({"year": [2000], "temperature": [8.0]})
        text_in_column = pd.DataFrame({"year": [2000, 2001], "temperature": [8.0, "warm"], "gas": [370.0, 372.0]})
        self.assertFalse(check_table(None))
        self.assertFalse(check_table(no_gas_column))
        self.assertFalse(check_table(text_in_column))

    def test_start_year_message(self):
        data = pd.DataFrame({"year": [1995, 1996, 1997]})
        self.assertIn("(1995)", start_year_message(1990, data))   # data starts later than 1990
        self.assertEqual(start_year_message(1995, data), "")       # data starts in time

    # ---------- Step 2: permutation tests ----------

    def test_calculate_slope(self):
        x = np.array([1, 2, 3, 4, 5])
        y = 2 * x + 1
        self.assertAlmostEqual(calculate(x, y, "trend"), 2.0)

    def test_calculate_correlation(self):
        x = np.array([1, 2, 3, 4, 5])
        self.assertAlmostEqual(calculate(x, 3 * x, "correlation"), 1.0)
        self.assertAlmostEqual(calculate(x, -x, "correlation"), -1.0)

    def test_remove_trend(self):
        # points exactly on a line: after removing the trend nothing is left
        x = np.array([2000, 2001, 2002, 2003])
        deviations = remove_trend(x, 0.5 * x - 3)
        for value in deviations:
            self.assertAlmostEqual(value, 0.0)

    def test_permutation_test_with_trend(self):
        np.random.seed(1)
        years = np.arange(1990, 2020)
        temperatures = 10 + 0.1 * (years - 1990) + np.random.normal(0, 0.3, len(years))
        real_result, p_value, shuffled_results = permutation_test(years, temperatures, "trend", 1000)
        self.assertEqual(len(shuffled_results), 1000)
        self.assertLess(p_value, 0.05)

    def test_permutation_test_without_trend(self):
        np.random.seed(1)
        years = np.arange(1990, 2020)
        temperatures = np.random.normal(10, 1, len(years))   # only random noise, no trend
        real_result, p_value, shuffled_results = permutation_test(years, temperatures, "trend", 1000)
        self.assertGreater(p_value, 0.05)

    def test_permutation_test_too_few_years(self):
        result = permutation_test([2000, 2001], [8.0, 8.5], "trend", 100)
        self.assertEqual(result, (None, None, None))

    # ---------- Step 3: Monte Carlo simulation ----------

    def test_monte_carlo_number_of_results(self):
        np.random.seed(1)
        years = np.arange(2000, 2020)
        temperatures = 10 + 0.05 * (years - 2000) + np.random.normal(0, 0.5, len(years))
        future_years, all_simulations = monte_carlo_future(years, temperatures, 2030, 100)
        self.assertEqual(future_years, list(range(2020, 2031)))
        self.assertEqual(len(all_simulations), 100)
        self.assertEqual(len(all_simulations[0]), 11)

    def test_monte_carlo_exact_line(self):
        # without random ups and downs every simulation must continue the line
        years = np.arange(2000, 2020)
        temperatures = 10 + 0.05 * (years - 2000)
        future_years, all_simulations = monte_carlo_future(years, temperatures, 2025, 10)
        for simulation in all_simulations:
            for i in range(len(future_years)):
                expected = 10 + 0.05 * (future_years[i] - 2000)
                self.assertAlmostEqual(simulation[i], expected)

    def test_summarize_simulations(self):
        # 101 simulations with the values 0, 1, 2, ... 100 for one future year
        all_simulations = []
        for value in range(101):
            all_simulations.append([value])
        summary = summarize_simulations([2030], all_simulations)
        self.assertEqual(summary["median"][0], 50.0)
        self.assertEqual(summary["lower (5 %)"][0], 5.0)
        self.assertEqual(summary["upper (95 %)"][0], 95.0)


if __name__ == "__main__":
    unittest.main()
