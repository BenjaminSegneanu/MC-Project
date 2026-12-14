import pandas as pd
from Functions import (select_from_dictionary, load_gas_data, ask_dates, load_temperature, adjust_the_date,
                       annual_average, add_daily_mean, merge_tables, remove_current_year, check_table, start_year_message,
                       permutation_test, print_test_result, remove_trend,
                       ask_end_year, monte_carlo_future, summarize_simulations,
                       plot_permutation_test, plot_future)
from Datasources import source_gas_concentrations, cities, current_year, temperature_options

number_of_permutations = 10000
number_of_simulations = 1000

# Step 1: choose and prepare the data.
# The loop repeats until we have a table that is good enough for the calculations.
while True:
    print("\nChoose a gas:")
    gas = select_from_dictionary(source_gas_concentrations)
    gas_url_link, unit = source_gas_concentrations[gas]
    gas_data = load_gas_data(gas_url_link)

    print("\nChoose a city:")
    city = select_from_dictionary(cities)
    latitude, longitude = cities[city]
    start_date, end_date = ask_dates()

    print("\nChoose the temperature:")
    temperature_choice = select_from_dictionary(temperature_options)
    temperature_column = temperature_options[temperature_choice]

    city_temperature_data = load_temperature(latitude, longitude, start_date, end_date)

    if gas_data is None or city_temperature_data is None:
        print("Download failed. Please try again.")
        continue

    city_temperature_data = adjust_the_date(city_temperature_data, "time")
    city_temperature_data = add_daily_mean(city_temperature_data)
    if city_temperature_data is None:
        print("Please try again.")
        continue

    print(city_temperature_data.head())
    print(gas_data.head())

    average_annual_temperature = annual_average(city_temperature_data, temperature_column)
    average_annual_gas_concentration = annual_average(gas_data, "average")

    data = merge_tables(average_annual_temperature, temperature_column, average_annual_gas_concentration)
    data = remove_current_year(data)

    if check_table(data):
        break
    print("Please choose again.")

# Tell the user if the data starts later than the chosen start year (e.g. some gases are measured only since the 1990s)
message = start_year_message(int(start_date[:4]), data)   # start_date looks like "1980-01-01", [:4] is the year
if message != "":
    print(message)

print(f"\n{city}, {temperature_choice} (°C) and {gas} ({unit}) per year:")
print(data)


# Step 2: permutation tests
# Is there a trend in the temperature over the years?
trend, trend_p_value, shuffled_trends = permutation_test(data["year"], data["temperature"], "trend", number_of_permutations)
print_test_result("Temperature trend (°C per year)", trend, trend_p_value, number_of_permutations)

# Is there a trend in the gas concentration over the years?
gas_trend, gas_trend_p_value, shuffled_gas_trends = permutation_test(data["year"], data["gas"], "trend", number_of_permutations)
print_test_result(f"{gas} trend ({unit} per year)", gas_trend, gas_trend_p_value, number_of_permutations)

# Is the temperature correlated with the gas concentration?
correlation, correlation_p_value, shuffled_correlations = permutation_test(data["gas"], data["temperature"], "correlation", number_of_permutations)
print_test_result(f"Correlation between {gas} and temperature", correlation, correlation_p_value, number_of_permutations)


# Are the ups and downs correlated after the trends are removed?
# (Both values rise over time, so the normal correlation is high anyway.
#  Here we check: are years with more gas than expected also warmer than expected?)
gas_deviations = remove_trend(data["year"], data["gas"])
temperature_deviations = remove_trend(data["year"], data["temperature"])
if gas_deviations is not None and temperature_deviations is not None:
    detrended_correlation, detrended_p_value, shuffled_detrended = permutation_test(gas_deviations, temperature_deviations, "correlation", number_of_permutations)
else:
    detrended_correlation, detrended_p_value, shuffled_detrended = None, None, None
print_test_result(f"Correlation without trends ({gas} and temperature)", detrended_correlation, detrended_p_value, number_of_permutations)

# Step 3: Monte Carlo simulation of the future
end_year = ask_end_year(data["year"].max())
future_years, all_simulations = monte_carlo_future(data["year"], data["temperature"], end_year, number_of_simulations)

if all_simulations is not None:
    summary = summarize_simulations(future_years, all_simulations)
    if summary is not None:
        print(f"\nFuture {temperature_choice} temperature in {city} ({number_of_simulations} simulations):")
        print(summary.round(2).to_string(index=False))
        last_row = summary.iloc[-1]
        print(f"\nIn {end_year}: about {last_row['median']:.1f} °C, "
              f"90 % of the simulations are between {last_row['lower (5 %)']:.1f} and {last_row['upper (95 %)']:.1f} °C.")


# Step 4: plots (each window must be closed before the next one opens)
if trend is not None:
    plot_permutation_test(shuffled_trends, trend, f"Permutation test: temperature trend in {city}",
                          "Slope (°C per year)")
if gas_trend is not None:
    plot_permutation_test(shuffled_gas_trends, gas_trend, f"Permutation test: {gas} trend",
                          f"Slope ({unit} per year)")
if correlation is not None:
    plot_permutation_test(shuffled_correlations, correlation, f"Permutation test: {gas} and temperature in {city}",
                          "Correlation")
if detrended_correlation is not None:
    plot_permutation_test(shuffled_detrended, detrended_correlation,
                          f"Permutation test: {gas} and temperature without trends", "Correlation")
if all_simulations is not None and summary is not None:
    plot_future(data["year"], data["temperature"], summary,
                f"{temperature_choice} temperature in {city}: past and simulated future")