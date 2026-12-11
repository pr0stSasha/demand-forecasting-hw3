"""инференс без обучения: подгружаем готовые модели и прогнозируем"""

import os
import pandas as pd
from SalesForecast import SalesForecast

_HERE = os.path.dirname(os.path.abspath(__file__))

sales    = pd.read_csv(os.path.join(_HERE, 'data', 'shop_sales.csv'))
calendar = pd.read_csv(os.path.join(_HERE, 'data', 'shop_sales_dates.csv'))
prices   = pd.read_csv(os.path.join(_HERE, 'data', 'shop_sales_prices.csv'))

fc = SalesForecast(store_id='STORE_1')
df = fc.preprocess(sales, calendar, prices)

# модели уже сохранены в models/
fc.load_models()

for horizon in ['week', 'month', 'quarter']:
    preds = fc.predict(df, horizon=horizon)
    mae, rmse = fc.evaluate(df, horizon=horizon, plot=False)
    print(f'{horizon}: MAE={mae:.2f}, RMSE={rmse:.2f}, строк в прогнозе={preds.shape[0]}')
