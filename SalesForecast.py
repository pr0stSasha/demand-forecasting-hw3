import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


class SalesForecast:
    """Класс для прогнозирования продаж на неделю, месяц и квартал"""

    HORIZONS = {'week': 7, 'month': 30, 'quarter': 90}

    def __init__(self, store_id='STORE_1', models_dir=None):
        self.store_id = store_id
        self.models_dir = models_dir or os.path.join(_THIS_DIR, 'models')
        self.models = {}
        self.feature_cols = {}
        os.makedirs(self.models_dir, exist_ok=True)

    def preprocess(self, sales, calendar, prices):
        # только наш магазин
        sales = sales[sales.store_id == self.store_id].copy()

        # собираем всё в один датафрейм
        df = sales.merge(calendar, on='date_id', how='left')
        df = df.merge(prices[prices.store_id == self.store_id],
                      on=['item_id', 'wm_yr_wk'], how='left')

        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values(['item_id', 'date']).reset_index(drop=True)

        # пропуски в цене
        df['sell_price'] = df.groupby('item_id')['sell_price'].ffill().bfill()

        # флаг праздника и кэшбэк
        df['is_event'] = df['event_name_1'].notna().astype(int)
        df['cashback'] = df['CASHBACK_' + self.store_id]

        # лаги продаж по каждому товару
        for lag in self.HORIZONS.values():
            df[f'lag_{lag}'] = df.groupby('item_id')['cnt'].shift(lag)

        df = df.dropna(subset=['lag_7', 'lag_30', 'lag_90'])
        return df.reset_index(drop=True)

    def _make_X(self, df):
        feats = df[['wday', 'month', 'sell_price', 'is_event', 'cashback',
                    'lag_7', 'lag_30', 'lag_90']]
        dummies = pd.get_dummies(df['item_id'], prefix='item')
        X = pd.concat([feats.reset_index(drop=True),
                       dummies.reset_index(drop=True)], axis=1)
        return X

    def _make_xy(self, df):
        X = self._make_X(df)
        y = df['cnt'].values
        return X, y

    def _split(self, df, horizon):
        n = self.HORIZONS[horizon]
        test = df[df.date >= df.date.max() - pd.Timedelta(days=n - 1)]
        train = df[df.date < test.date.min()]
        return train, test

    def _recursive_predict(self, train, test, model, horizon):
        # рекуррентный прогноз: каждый день предсказываем и добавляем в историю
        # свои прогнозы, чтобы в тесте не было утечки
        hist = train[['item_id', 'date', 'cnt']].copy()
        preds = []
        for d in sorted(test['date'].unique()):
            day = test[test['date'] == d].copy()
            for lag in self.HORIZONS.values():
                lag_date = d - pd.Timedelta(days=lag)
                vals = hist[hist['date'] == lag_date].set_index('item_id')['cnt']
                day[f'lag_{lag}'] = day['item_id'].map(vals).fillna(0)
            X = self._make_X(day).reindex(columns=self.feature_cols[horizon], fill_value=0)
            day['pred'] = model.predict(X)
            preds.append(day[['item_id', 'date', 'pred']])
            hist = pd.concat(
                [hist, day[['item_id', 'date', 'pred']].rename(columns={'pred': 'cnt'})],
                ignore_index=True)
        return pd.concat(preds, ignore_index=True)

    def fit(self, df, horizon='week'):
        train, test = self._split(df, horizon)
        X_train, y_train = self._make_xy(train)

        model = GradientBoostingRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            random_state=42)
        model.fit(X_train, y_train)

        self.models[horizon] = model
        self.feature_cols[horizon] = X_train.columns.tolist()
        self._save(horizon)

        preds = self._recursive_predict(train, test, model, horizon)
        plot_df = test[['item_id', 'date', 'cnt']].merge(preds, on=['item_id', 'date'])
        mae = mean_absolute_error(plot_df['cnt'], plot_df['pred'])
        rmse = np.sqrt(mean_squared_error(plot_df['cnt'], plot_df['pred']))
        return {'horizon': horizon, 'mae': mae, 'rmse': rmse}

    def evaluate(self, df, horizon='week', plot=True):
        train, test = self._split(df, horizon)
        model = self.models[horizon]

        preds = self._recursive_predict(train, test, model, horizon)
        plot_df = test[['item_id', 'date', 'cnt']].merge(preds, on=['item_id', 'date'])

        mae_item = mean_absolute_error(plot_df['cnt'], plot_df['pred'])
        rmse_item = np.sqrt(mean_squared_error(plot_df['cnt'], plot_df['pred']))

        daily = plot_df.groupby('date')[['cnt', 'pred']].sum().reset_index()

        mae_store = mean_absolute_error(daily['cnt'], daily['pred'])
        rmse_store = np.sqrt(mean_squared_error(daily['cnt'], daily['pred']))

        window = 1 if horizon == 'week' else 7
        if window > 1:
            tail = train.groupby('date')['cnt'].sum().tail(window - 1).reset_index()
            tail['pred'] = tail['cnt']
            full_daily = pd.concat([tail, daily], ignore_index=True)
            full_daily['cnt_smooth'] = full_daily['cnt'].rolling(window).mean()
            full_daily['pred_smooth'] = full_daily['pred'].rolling(window).mean()
            daily = full_daily.iloc[window - 1:].reset_index(drop=True)
        else:
            daily['cnt_smooth'] = daily['cnt']
            daily['pred_smooth'] = daily['pred']

        if plot:
            plt.figure(figsize=(12, 4))
            plt.plot(daily.date, daily.cnt_smooth, label='факт')
            plt.plot(daily.date, daily.pred_smooth, label='прогноз', linestyle='--')
            title_suffix = '' if window == 1 else f' (скользящее среднее {window} дн.)'
            plt.title(
                f'{horizon}{title_suffix} | '
                f'По товарам: MAE={mae_item:.2f}, RMSE={rmse_item:.2f} | '
                f'По магазину: MAE={mae_store:.1f}, RMSE={rmse_store:.1f}'
            )
            plt.legend()
            plt.tight_layout()
            plt.show()
        return mae_item, rmse_item

    def _save(self, horizon):
        data = {'model': self.models[horizon], 'features': self.feature_cols[horizon]}
        path = os.path.join(self.models_dir, f'model_{horizon}.pkl')
        with open(path, 'wb') as f:
            pickle.dump(data, f)

    def load_models(self):
        for horizon in self.HORIZONS:
            path = os.path.join(self.models_dir, f'model_{horizon}.pkl')
            with open(path, 'rb') as f:
                data = pickle.load(f)
            self.models[horizon] = data['model']
            self.feature_cols[horizon] = data['features']

    def predict(self, df, horizon='week'):
        if not self.models:
            self.load_models()
        train, test = self._split(df, horizon)
        preds = self._recursive_predict(train, test, self.models[horizon], horizon)
        return preds.rename(columns={'pred': 'cnt_pred'})[['date', 'item_id', 'cnt_pred']]