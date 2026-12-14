import csv
import pandas as pd
import datetime
import numpy as np
import matplotlib.pyplot as plt


def select_from_dictionary(data):

    for number, key in enumerate(data, start=1):
        print(f"{number}. {key}")

    while True:
        try:
            choice = int(input("Select by entering the corresponding number: "))
            if 1 <= choice <= len(data):
                selected_key = list(data.keys())[choice - 1]
                break
            else:
                print("Invalid choice. Please select a valid number.")
        except ValueError:
            print("Invalid input. Please enter a number.")

    return selected_key

def load_gas_data(link):
    """Download one NOAA monthly mean file and return it as a DataFrame."""
    try:
        data_gas = pd.read_csv(link, comment="#")
        return data_gas
    except Exception as e:
        print("The download didn't work")
        print(e)
        return None



def ask_dates():
    """Ask for a start year (1980 to now). Return start_date and end_date as text."""
    current_year = datetime.date.today().year

    while True:
        try:
            start_year = int(input("Enter the start year (e.g., 2000): "))
            if 1980 <= start_year <= current_year:
                break
            else:
                print(f"Invalid year. Please enter a year between 1980 and {current_year}.")
        except ValueError:
            print("Invalid input. Please enter a valid year.")

    start_date = f"{start_year}-01-01"
    end_date = str(datetime.date.today())
    return start_date, end_date


def load_temperature(latitude, longitude, start_date, end_date):
    """Download daily temperature data from Open-Meteo. Return a DataFrame, or None on failure."""
    url_temperature = (
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={latitude}&longitude={longitude}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&daily=temperature_2m_max,temperature_2m_min&timezone=auto&format=csv"
    )

    try:
        data_temperature = pd.read_csv(url_temperature, skiprows=2)
        return data_temperature
    except Exception as e:
        print("Failed to download temperature data.")
        print(e)
        return None


def adjust_the_date(data, date_column):
    """ Checks whether there is a column year in the table. If not, it derives a year from the existing data format and creates new column"""
    if "year" not in data.columns:
        try:
            data["year"] = pd.to_datetime(data[date_column]).dt.year
        except Exception as e:
            print("Failed to derive year from the specified column.")
            print(e)
            return None
    return data

def annual_average(data, value_column):
    """Return a table with one row per year: the mean of value_column."""
    result = data.groupby("year")[value_column].mean().reset_index()
    return result

def add_daily_mean(data):
    """Add a new column with the daily mean temperature: (max + min) / 2."""
    try:
        data["temperature_mean (°C)"] = (data["temperature_2m_max (°C)"] + data["temperature_2m_min (°C)"]) / 2
        return data
    except Exception as e:
        print("Failed to calculate the daily mean temperature.")
        print(e)
        return None


def merge_tables(temperature_table, temperature_column, gas_table):
    """Join the yearly temperature and the yearly gas table by year.
    Only years that are in both tables stay. Return a table with the columns year, temperature, gas."""
    try:
        temperature_table = temperature_table.rename(columns={temperature_column: "temperature"})
        gas_table = gas_table.rename(columns={"average": "gas"})
        merged_table = pd.merge(temperature_table, gas_table, on="year")
        merged_table = merged_table.dropna()   # remove rows with empty values
        return merged_table
    except Exception as e:
        print("Failed to merge the temperature and gas tables.")
        print(e)
        return None


def remove_current_year(data):
    """Remove the current year, because it is not complete yet."""
    current_year = datetime.date.today().year
    try:
        data = data[data["year"] < current_year]
        return data
    except Exception as e:
        print("Failed to remove the current year.")
        print(e)
        return None


def check_table(data):
    """Check if the table exists, has the right columns and contains numbers. Return True or False."""
    if data is None:
        print("There is no table.")
        return False

    if len(data) == 0:
        print("The table is empty.")
        return False

    for column in ["year", "temperature", "gas"]:
        if column not in data.columns:
            print(f"The column '{column}' is missing.")
            return False
        try:
            data[column].astype(float)   # works only if every value is a number
        except Exception:
            print(f"The column '{column}' does not contain only numbers.")
            return False

    print(f"The table is ready: {len(data)} years, from {data['year'].min()} to {data['year'].max()}.")
    return True


def start_year_message(requested_start_year, data):
    """If the data starts later than the year the user asked for, return a message about it.
    Otherwise return an empty text."""
    first_year = data["year"].min()
    if first_year > requested_start_year:
        return (f"There is no data for {requested_start_year}-{first_year - 1}, "
                f"so we take the first possible year ({first_year}) to start from.")
    return ""


def calculate(x, y, test_type):
    """Return the slope of the straight line through x and y (test_type "trend")
    or the correlation between x and y (test_type "correlation")."""
    if test_type == "trend":
        slope, intercept = np.polyfit(x, y, 1)   # straight line: y = slope * x + intercept
        return slope
    else:
        correlation = np.corrcoef(x, y)[0, 1]    # number between -1 and 1
        return correlation


def remove_trend(x, y):
    """Remove the straight trend line from y. Return only the ups and downs:
    how much each value is above (+) or below (-) the trend line."""
    try:
        x = np.array(x)
        y = np.array(y)
        slope, intercept = np.polyfit(x, y, 1)
        deviations = y - (slope * x + intercept)
        return deviations
    except Exception as e:
        print("Failed to remove the trend.")
        print(e)
        return None


def permutation_test(x, y, test_type, number_of_permutations):
    """Permutation test: shuffle y many times and count how often the shuffled result
    is at least as strong as the real one. Return the real result, the p-value and all shuffled results."""
    if len(x) < 3:
        print("At least 3 years are needed for the test.")
        return None, None, None

    try:
        real_result = calculate(x, y, test_type)

        shuffled_results = []
        count = 0
        for i in range(number_of_permutations):
            shuffled_y = np.random.permutation(y)    # same values, random order
            shuffled_result = calculate(x, shuffled_y, test_type)
            shuffled_results.append(shuffled_result)
            if abs(shuffled_result) >= abs(real_result):   # abs: rising and falling both count
                count += 1

        p_value = count / number_of_permutations
        return real_result, p_value, shuffled_results
    except Exception as e:
        print(f"The {test_type} test failed.")
        print(e)
        return None, None, None


def describe_test_result(name, real_result, p_value, number_of_permutations):
    """Return the result of a permutation test as text."""
    if real_result is None:
        return f"{name}: no result."

    text = f"{name}: {real_result:.4f}\n"
    if p_value == 0:
        text += f"p-value: below {1 / number_of_permutations} (no shuffled result was as strong)\n"
    else:
        text += f"p-value: {p_value:.4f}\n"

    if p_value < 0.05:
        text += "This is unlikely to be chance (p < 0.05)."
    else:
        text += "This could be chance (p >= 0.05)."
    return text


def print_test_result(name, real_result, p_value, number_of_permutations):
    """Print the result of a permutation test in words."""
    print("\n" + describe_test_result(name, real_result, p_value, number_of_permutations))


def prepare_data(gas_url_link, latitude, longitude, start_date, end_date, temperature_column):
    """Download and prepare the data without asking anything (used by the GUI).
    Return the merged table with the columns year, temperature, gas, or None if something failed."""
    gas_data = load_gas_data(gas_url_link)
    city_temperature_data = load_temperature(latitude, longitude, start_date, end_date)
    if gas_data is None or city_temperature_data is None:
        return None

    city_temperature_data = adjust_the_date(city_temperature_data, "time")
    city_temperature_data = add_daily_mean(city_temperature_data)
    if city_temperature_data is None:
        return None

    try:
        average_annual_temperature = annual_average(city_temperature_data, temperature_column)
        average_annual_gas_concentration = annual_average(gas_data, "average")
    except Exception as e:
        print("Failed to calculate the annual averages.")
        print(e)
        return None

    data = merge_tables(average_annual_temperature, temperature_column, average_annual_gas_concentration)
    data = remove_current_year(data)
    if check_table(data):
        return data
    return None


def ask_end_year(last_year):
    """Ask until which year the future should be simulated. Return the end year."""
    while True:
        try:
            end_year = int(input(f"Simulate the future until which year? ({last_year + 1} to 2100): "))
            if last_year < end_year <= 2100:
                return end_year
            else:
                print(f"Invalid year. Please enter a year between {last_year + 1} and 2100.")
        except ValueError:
            print("Invalid input. Please enter a valid year.")


def monte_carlo_future(years, temperatures, end_year, number_of_simulations):
    """Simulate possible future temperatures with a bootstrap.
    In every simulation: pick past years by chance (the same year can be picked more than once),
    fit a new trend line through them, then future temperature = trend value + a random past deviation.
    Return the list of future years and a list with all simulations."""
    try:
        years = np.array(years)                 # turn the table columns into simple number lists
        temperatures = np.array(temperatures)

        # trend line through all past data
        slope, intercept = np.polyfit(years, temperatures, 1)

        # how much each past year was above (+) or below (-) the trend line
        deviations = temperatures - (slope * years + intercept)

        future_years = list(range(years.max() + 1, end_year + 1))

        all_simulations = []
        for i in range(number_of_simulations):
            # bootstrap: pick random positions in the table, as many as there are years
            # (a line needs at least 2 different years, so pick again if that is not the case)
            while True:
                random_positions = np.random.choice(len(years), len(years))
                sample_years = years[random_positions]
                sample_temperatures = temperatures[random_positions]
                if len(set(sample_years)) >= 2:
                    break

            # a new trend line for this simulation
            sample_slope, sample_intercept = np.polyfit(sample_years, sample_temperatures, 1)

            simulation = []
            for year in future_years:
                trend_value = sample_slope * year + sample_intercept
                random_deviation = np.random.choice(deviations)   # pick one past deviation by chance
                simulation.append(trend_value + random_deviation)
            all_simulations.append(simulation)

        return future_years, all_simulations
    except Exception as e:
        print("The Monte Carlo simulation failed.")
        print(e)
        return None, None


def summarize_simulations(future_years, all_simulations):
    """Return a table with one row per future year: the median and the range
    where 90 % of the simulations are (between the 5th and the 95th percentile)."""
    try:
        all_simulations = np.array(all_simulations)   # rows = simulations, columns = years
        # axis=0 means: calculate down each column, so we get one number per year
        summary = pd.DataFrame({
            "year": future_years,
            "median": np.median(all_simulations, axis=0),
            "lower (5 %)": np.percentile(all_simulations, 5, axis=0),
            "upper (95 %)": np.percentile(all_simulations, 95, axis=0),
        })
        return summary
    except Exception as e:
        print("Failed to summarize the simulations.")
        print(e)
        return None


def plot_permutation_test(shuffled_results, real_result, title, x_label):
    """Histogram of the shuffled results with a red line at the real result.
    If the red line is far outside the histogram, the real result is unlikely to be chance."""
    try:
        plt.figure()
        plt.hist(shuffled_results, bins=50, color="lightgray", edgecolor="gray", label="Shuffled data")
        plt.axvline(real_result, color="red", linewidth=2, label=f"Real data: {real_result:.4f}")
        plt.title(title)
        plt.xlabel(x_label)
        plt.ylabel("Number of shuffles")
        plt.legend()
        plt.show()   # the program continues when the window is closed
    except Exception as e:
        print("Failed to draw the permutation test plot.")
        print(e)


def plot_future(years, temperatures, summary, title):
    """Past temperatures as points, the simulated future as a median line and a shaded 90 % band."""
    try:
        plt.figure()
        plt.plot(years, temperatures, "o-", color="black", label="Past (measured)")
        plt.fill_between(summary["year"], summary["lower (5 %)"], summary["upper (95 %)"],
                         color="orange", alpha=0.3, label="Future: 90 % of simulations")
        plt.plot(summary["year"], summary["median"], color="orange", linewidth=2, label="Future: median")
        plt.title(title)
        plt.xlabel("Year")
        plt.ylabel("Temperature (°C)")
        plt.legend()
        plt.show()
    except Exception as e:
        print("Failed to draw the future plot.")
        print(e)