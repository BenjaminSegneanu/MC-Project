import datetime
import tkinter as tk
from tkinter import messagebox
from Functions import (prepare_data, start_year_message, remove_trend, permutation_test, describe_test_result, monte_carlo_future,
                       summarize_simulations, plot_permutation_test, plot_future)
from Datasources import source_gas_concentrations, cities, temperature_options, current_year

number_of_permutations = 10000
number_of_simulations = 1000

# Here the results are stored, so that the plot buttons can use them later.
results = {}


def run_analysis():
    """Called when the button 'Run analysis' is clicked."""
    # 1. read the choices from the window
    gas = gas_choice.get()
    city = city_choice.get()
    temperature_choice = temperature_choice_variable.get()

    try:
        start_year = int(start_year_entry.get())
        end_year = int(end_year_entry.get())
    except ValueError:
        messagebox.showerror("Error", "Please enter the years as whole numbers, e.g. 2000.")
        return

    if not (1980 <= start_year < current_year):
        messagebox.showerror("Error", f"The start year must be between 1980 and {current_year - 1}.")
        return
    if not (current_year <= end_year <= 2100):
        messagebox.showerror("Error", f"The end year must be between {current_year} and 2100.")
        return

    # 2. download and prepare the data
    result_text.delete("1.0", tk.END)
    result_text.insert(tk.END, "Downloading data and calculating... please wait.\n")
    window.update()   # show the text now, before the calculation starts

    gas_url_link, unit = source_gas_concentrations[gas]
    latitude, longitude = cities[city]
    start_date = f"{start_year}-01-01"
    end_date = str(datetime.date.today())
    temperature_column = temperature_options[temperature_choice]

    data = prepare_data(gas_url_link, latitude, longitude, start_date, end_date, temperature_column)
    if data is None:
        messagebox.showerror("Error", "The data could not be prepared. See the messages in the terminal.")
        return

    # 3. permutation tests
    trend, trend_p_value, shuffled_trends = permutation_test(
        data["year"], data["temperature"], "trend", number_of_permutations)
    gas_trend, gas_trend_p_value, shuffled_gas_trends = permutation_test(
        data["year"], data["gas"], "trend", number_of_permutations)
    correlation, correlation_p_value, shuffled_correlations = permutation_test(
        data["gas"], data["temperature"], "correlation", number_of_permutations)

    # correlation of the ups and downs, after both trends are removed
    gas_deviations = remove_trend(data["year"], data["gas"])
    temperature_deviations = remove_trend(data["year"], data["temperature"])
    if gas_deviations is not None and temperature_deviations is not None:
        detrended_correlation, detrended_p_value, shuffled_detrended = permutation_test(
            gas_deviations, temperature_deviations, "correlation", number_of_permutations)
    else:
        detrended_correlation, detrended_p_value, shuffled_detrended = None, None, None

    # 4. Monte Carlo simulation of the future
    future_years, all_simulations = monte_carlo_future(
        data["year"], data["temperature"], end_year, number_of_simulations)
    summary = None
    if all_simulations is not None:
        summary = summarize_simulations(future_years, all_simulations)

    # 5. save the results for the plot buttons
    results["city"] = city
    results["gas"] = gas
    results["temperature_choice"] = temperature_choice
    results["data"] = data
    results["trend"] = trend
    results["shuffled_trends"] = shuffled_trends
    results["unit"] = unit
    results["gas_trend"] = gas_trend
    results["shuffled_gas_trends"] = shuffled_gas_trends
    results["correlation"] = correlation
    results["shuffled_correlations"] = shuffled_correlations
    results["detrended_correlation"] = detrended_correlation
    results["shuffled_detrended"] = shuffled_detrended
    results["summary"] = summary

    # 6. show the results in the window
    result_text.delete("1.0", tk.END)
    message = start_year_message(start_year, data)
    if message != "":
        result_text.insert(tk.END, message + "\n")
    result_text.insert(tk.END, f"{city}: {len(data)} years, from {data['year'].min()} to {data['year'].max()}\n\n")
    result_text.insert(tk.END, describe_test_result("Temperature trend (°C per year)",
                                                    trend, trend_p_value, number_of_permutations) + "\n\n")
    result_text.insert(tk.END, describe_test_result(f"{gas} trend ({unit} per year)",
                                                    gas_trend, gas_trend_p_value, number_of_permutations) + "\n\n")
    result_text.insert(tk.END, describe_test_result(f"Correlation between {gas} and temperature",
                                                    correlation, correlation_p_value, number_of_permutations) + "\n\n")
    result_text.insert(tk.END, describe_test_result(f"Correlation without trends ({gas} and temperature)",
                                                    detrended_correlation, detrended_p_value, number_of_permutations) + "\n\n")
    if summary is not None:
        last_row = summary.iloc[-1]
        result_text.insert(tk.END, f"Future ({number_of_simulations} simulations):\n"
                                   f"In {end_year}: about {last_row['median']:.1f} °C, 90 % of the simulations "
                                   f"are between {last_row['lower (5 %)']:.1f} and {last_row['upper (95 %)']:.1f} °C.\n")


def show_trend_plot():
    if results.get("trend") is None:
        messagebox.showinfo("No results", "Please run the analysis first.")
        return
    plot_permutation_test(results["shuffled_trends"], results["trend"],
                          f"Permutation test: temperature trend in {results['city']}", "Slope (°C per year)")


def show_gas_trend_plot():
    if results.get("gas_trend") is None:
        messagebox.showinfo("No results", "Please run the analysis first.")
        return
    plot_permutation_test(results["shuffled_gas_trends"], results["gas_trend"],
                          f"Permutation test: {results['gas']} trend", f"Slope ({results['unit']} per year)")


def show_correlation_plot():
    if results.get("correlation") is None:
        messagebox.showinfo("No results", "Please run the analysis first.")
        return
    plot_permutation_test(results["shuffled_correlations"], results["correlation"],
                          f"Permutation test: {results['gas']} and temperature in {results['city']}", "Correlation")


def show_detrended_plot():
    if results.get("detrended_correlation") is None:
        messagebox.showinfo("No results", "Please run the analysis first.")
        return
    plot_permutation_test(results["shuffled_detrended"], results["detrended_correlation"],
                          f"Permutation test: {results['gas']} and temperature without trends", "Correlation")


def show_future_plot():
    if results.get("summary") is None:
        messagebox.showinfo("No results", "Please run the analysis first.")
        return
    plot_future(results["data"]["year"], results["data"]["temperature"], results["summary"],
                f"{results['temperature_choice']} temperature in {results['city']}: past and simulated future")


# ---------- the window ----------
window = tk.Tk()
window.title("Climate and greenhouse gases - Monte Carlo")

# drop-down menus: the options come from the dictionaries in Datasources.py
gas_choice = tk.StringVar(value=list(source_gas_concentrations.keys())[0])
city_choice = tk.StringVar(value=list(cities.keys())[0])
temperature_choice_variable = tk.StringVar(value=list(temperature_options.keys())[0])

tk.Label(window, text="Gas:").grid(row=0, column=0, sticky="w", padx=5, pady=3)
tk.OptionMenu(window, gas_choice, *source_gas_concentrations.keys()).grid(row=0, column=1, sticky="ew")

tk.Label(window, text="City:").grid(row=1, column=0, sticky="w", padx=5, pady=3)
tk.OptionMenu(window, city_choice, *cities.keys()).grid(row=1, column=1, sticky="ew")

tk.Label(window, text="Temperature:").grid(row=2, column=0, sticky="w", padx=5, pady=3)
tk.OptionMenu(window, temperature_choice_variable, *temperature_options.keys()).grid(row=2, column=1, sticky="ew")

# text fields for the years
tk.Label(window, text=f"Start year (1980 to {current_year - 1}):").grid(row=3, column=0, sticky="w", padx=5, pady=3)
start_year_entry = tk.Entry(window)
start_year_entry.insert(0, "1990")
start_year_entry.grid(row=3, column=1, sticky="ew")

tk.Label(window, text=f"Simulate until year ({current_year} to 2100):").grid(row=4, column=0, sticky="w", padx=5, pady=3)
end_year_entry = tk.Entry(window)
end_year_entry.insert(0, "2050")
end_year_entry.grid(row=4, column=1, sticky="ew")

# buttons
tk.Button(window, text="Run analysis", command=run_analysis).grid(row=5, column=0, columnspan=2, pady=8)

result_text = tk.Text(window, width=70, height=24, wrap="word")
result_text.grid(row=6, column=0, columnspan=2, padx=5)

tk.Button(window, text="Plot: temperature trend", command=show_trend_plot).grid(row=7, column=0, pady=4)
tk.Button(window, text="Plot: gas trend", command=show_gas_trend_plot).grid(row=7, column=1, pady=4)
tk.Button(window, text="Plot: correlation", command=show_correlation_plot).grid(row=8, column=0, pady=(0, 8))
tk.Button(window, text="Plot: correlation without trends", command=show_detrended_plot).grid(row=8, column=1, pady=(0, 8))
tk.Button(window, text="Plot: future", command=show_future_plot).grid(row=9, column=0, columnspan=2, pady=(0, 8))

window.mainloop()