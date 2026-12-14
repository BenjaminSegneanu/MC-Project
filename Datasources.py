import datetime

source_gas_concentrations = {

    "CO2": (
        "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_gl.csv",
            "ppm",
    ),
    "CH4": (
        "https://gml.noaa.gov/webdata/ccgg/trends/ch4/ch4_mm_gl.csv",
            "ppb",
    ),
    "N2O": (
        "https://gml.noaa.gov/webdata/ccgg/trends/n2o/n2o_mm_gl.csv",
            "ppb",
    ),
    "SF6": (
        "https://gml.noaa.gov/webdata/ccgg/trends/sf6/sf6_mm_gl.csv",
            "ppt",
    ),

}

cities = {
    "Vienna":    (48.21, 16.37),
    "Graz":      (47.07, 15.44),
    "Linz":      (48.31, 14.29),
    "Salzburg":  (47.81, 13.04),
    "Innsbruck": (47.26, 11.39),
}

current_year = datetime.date.today().year

# Which temperature column is used for the calculations.
# The daily mean is not in the downloaded file - it is calculated in add_daily_mean().
temperature_options = {
    "Daily maximum": "temperature_2m_max (°C)",
    "Daily minimum": "temperature_2m_min (°C)",
    "Daily mean (max + min) / 2": "temperature_mean (°C)",
}