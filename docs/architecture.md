# Architecture

> [← README](../README.md)

Notes for someone who changes the code. The [report](https://nawfel-9.github.io/solar_forecasting_project/) explains the method and the results.

```mermaid
flowchart LR
    weather["Weather file"] --> gen["build_generation_data.py"] --> power["energy_generated.csv<br/>hourly, W"]
    bills["Monthly bills"] --> cons["build_consumption_data.py"] --> demand["energy_consumed.csv, energy_cost.csv<br/>weekly"]
    power --> lstm["SolarModel<br/>LSTM with attention"]
    demand --> sarima["SARIMA<br/>two models"]
    lstm & sarima --> align["align_forecast_data<br/>one row per hour"]
    align --> savings["calculate_financial_summary"] --> app["app.py"]
```

| File | Role |
|---|---|
| `app.py` | page of the application |
| `config.yaml`, `utils/config_loader.py` | settings and folders |
| `models/solar.py` | loads the solar model and makes forecasts of any length |
| `models/lstm_model.py` | the network |
| `models/sarima_model.py` | fits, loads and runs the demand models |
| `utils/preprocessing.py` | reads the prepared data, calendar values, common time axis |
| `utils/evaluation.py` | hourly balance and savings |
| `utils/visualisation.py` | charts |
| `train/`, `scripts/` | training, preparation of the data |

## Data

**Generation.** pvlib computes the light received by the panels, their temperature, then their power (PVWatts). The result has 131,472 hours and five columns: the power in watts, then the hour and the day of the year, each as a sine and a cosine. Two neighbouring hours, such as 23:00 and 00:00, then have close values.

**Demand.** The bills are monthly. Each month is split into 4 or 5 weeks that add up to its total, with random differences of about 15%, always the same. The first week starts on January 1, 2010. This gives 702 weeks, up to June 2023.

**Split of the generation.** In order of date: 68% for training, 12% for validation, 20% for the final test. The scaling is computed on the training part. The demand models are fitted on all the weeks for the application, and without the last 52 to measure them.

## Solar model

The network reads 168 hours and gives the next 12. For a longer forecast, `SolarModel.roll` puts these 12 hours at the end of the window, removes the 12 oldest, and starts again. The calendar values of the future are known, only the power is predicted.

The power is scaled to a mean of 0, so 0 W at night is a negative number. The last layer must therefore be able to give negative values. Negative power is removed after the conversion to watts.

About 97% of the attention goes to the first four hours of the window. The network reads the week in both directions, and this is where the backward reading ends. Attention does not pick out moments such as the same hour yesterday.

## Demand models

SARIMA (1,1,1)(1,1,0) with a season of 52 weeks, for the consumption and for the cost. The history of the demand ends in June 2023 and that of the plant in December 2023. `weekly_steps_to_cover` counts the weeks needed to cross this gap and reach the end of the solar forecast.

## From forecasts to savings

`align_forecast_data` gives one row per hour:

| Column | From |
|---|---|
| `generation_kw` | solar model, reference plant |
| `consumption_kwh` | weekly consumption divided by 168 |
| `cost_per_kwh` | weekly cost divided by weekly consumption |

It refuses a demand forecast that does not cover all the hours, instead of repeating the last week.

`calculate_financial_summary` scales the generation to the user's plant, applies the losses, then compares it with the consumption **for each hour**. What is not used at that moment is sold, and what is missing is bought. The savings are the cost without solar minus the cost with solar.

The two parts of `config.yaml` that describe the reference plant, `generation_estimation.system_pdc0_watts` and `lstm_reference_system`, must agree.
