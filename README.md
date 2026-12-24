# SolarPower Forecast

Forecasts the output of a solar plant and the electricity demand of New York City public housing, then estimates the money saved, hour by hour.

**[Read the project report](https://nawfel-9.github.io/solar_forecasting_project/)** · [Lire le rapport en français](https://nawfel-9.github.io/solar_forecasting_project/fr/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/preview-dark.png">
  <img src="docs/preview-light.png" alt="Solar history goes through an LSTM, demand history through SARIMA, and both meet in an hourly balance that gives the savings">
</picture>

Two histories, two models and one hourly balance.

## Results

| Question | Answer |
|---|---|
| Is the solar forecast stable over a year? | Yes. Yearly energy is 4.3% too low on average. |
| Does the neural network beat a simple rule? | Not yet: 618 kW mean error, against 597 kW for the average of past years at the same date and hour. |
| Is the demand forecast useful? | Yes: 12.6% error, against 17.5% when last year is repeated. |
| What does the default 7.5 MW plant save? | About $1.81 million in the first simulated year. |

## Quick start

Python 3.11 is recommended.

```bash
git clone https://github.com/Nawfel-9/solar_forecasting_project
cd solar_forecasting_project
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python train/train_sarima.py   # once, a few minutes
streamlit run app.py           # http://localhost:8501
```

For a graphics card, choose the matching version with the [PyTorch selector](https://pytorch.org/get-started/locally/). The solar model is included. The [guide](https://nawfel-9.github.io/solar_forecasting_project/guide/retrain/) explains how to change the location or the plant and train again.

## Structure

| Path | Content |
|---|---|
| `app.py` | the Streamlit application |
| `config.yaml` | every path and setting |
| `scripts/`, `data/preprocessed/` | preparation of the data, and its result |
| `train/`, `models/` | training, models and saved files |
| `utils/` | alignment, savings, charts |
| `docs/` | source of the report; `docs/evaluation/evaluate.py` repeats the measurements |

## Documentation

- **[Project report](https://nawfel-9.github.io/solar_forecasting_project/)**, in English and [French](https://nawfel-9.github.io/solar_forecasting_project/fr/): method, figures, measured results and limits.
- Developer notes: [architecture](docs/architecture.md), [data](docs/data_pipeline.md), [models](docs/models.md), [inference](docs/inference_pipeline.md).

## Authors

[Naoufal El Khamkhoumi](https://github.com/Nawfel-9), Ilias Boudrika.
