"""Compatibility helpers for the legacy ordered hourly CSV files."""
import pandas as pd


def daily_means(values, min_hours=18):
    if not 1 <= min_hours <= 24:
        raise ValueError("min_hours must be 1 to 24")
    x = pd.to_numeric(pd.Series(values).reset_index(drop=True), errors='coerce')
    valid = x.where((x >= 0) & (x < float('inf')))
    by_day = valid.groupby(valid.index // 24)
    return by_day.mean().where(by_day.count() >= min_hours).tolist()


def yearly(year):
    return daily_means(pd.read_csv(f'Data/AQI/aqi{year}.csv')['PM2.5'])

def avg_data_2013():
    return yearly(2013)


def avg_data_2014():
    return yearly(2014)


def avg_data_2015():
    return yearly(2015)


def avg_data_2016():
    return yearly(2016)


def avg_data_2017():
    return yearly(2017)


def avg_data_2018():
    return yearly(2018)


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    for year in range(2013, 2017):
        plt.plot(yearly(year), label=str(year))
    plt.xlabel('Day index')
    plt.ylabel('PM2.5')
    plt.legend()
    plt.show()
