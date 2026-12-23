"""Next-day PM2.5 from a dated daily CSV, using only observations through today."""
import sys
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


def features(raw):
    df = raw[['city','date','pm25']].copy()
    df['date'] = pd.to_datetime(df.date, errors='raise').dt.normalize()
    if df[['city','date']].isna().any().any() or df.duplicated(['city','date']).any():
        raise ValueError('Need one unique city/date key per observation')
    x = pd.to_numeric(df.pm25, errors='coerce')
    df['pm25'] = x.where((x >= 0) & (x < float('inf')))
    # Calendar joins prevent a gap from becoming a false one-day lag.
    for lag, name in [(1,'yesterday'), (7,'week_ago'), (-1,'tomorrow')]:
        shifted = df[['city','date','pm25']].rename(columns={'pm25':name})
        shifted['date'] += pd.Timedelta(days=lag)
        df = df.merge(shifted, on=['city','date'], how='left', validate='one_to_one')
    return df.dropna().sort_values(['date','city'])


def benchmark(raw):
    data = features(raw)
    days = data.date.unique()
    if len(days) < 10:
        raise ValueError('Need at least ten usable forecast dates')
    cutoff = pd.Timestamp(days[int(.8*len(days))])
    train = data[data.date + pd.Timedelta(days=1) < cutoff]
    test = data[data.date >= cutoff].copy()
    columns = ['pm25','yesterday','week_ago']
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(train[columns],train.tomorrow)
    test['forecast'] = model.predict(test[columns])
    return pd.DataFrame([dict(city=city, test_start=cutoff, n=len(g),
                              persistence_mae=mean_absolute_error(g.tomorrow,g.pm25),
                              forest_mae=mean_absolute_error(g.tomorrow,g.forecast))
                         for city,g in test.groupby('city')])


if __name__ == '__main__':
    print(benchmark(pd.read_csv(sys.argv[1])).to_string(index=False))
