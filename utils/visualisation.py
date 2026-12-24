"""Charts of the application."""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

TITLES = {
    "power": "Power of your plant (kW)",
    "cost": "Electricity cost ($ per week)",
    "consumed": "Electricity consumption (kWh per week)",
}
PAST, FUTURE = "cornflowerblue", "darkorange"


def forecast_chart(history: dict[str, pd.Series], forecast: dict[str, pd.DataFrame]) -> go.Figure:
    """
    The end of the history, then the forecast, for each of the TITLES.

    A forecast is a table with a column mean and, if they are known, the limits low and high.
    """
    figure = make_subplots(rows=3, cols=1, subplot_titles=list(TITLES.values()), vertical_spacing=0.09)
    for row, name in enumerate(TITLES, start=1):
        past, future = history[name], forecast[name]

        def line(x, y, label, **style):
            figure.add_trace(go.Scatter(x=x, y=y, name=label, mode="lines", showlegend=row == 1, **style), row, 1)

        line(past.index, past, "History", line_color=PAST)
        line(future.index, future["mean"], "Forecast", line_color=FUTURE)
        if "low" in future:
            for side, fill in (("low", None), ("high", "tonexty")):
                line(future.index, future[side], "95% interval", line_width=0, fill=fill,
                     fillcolor="rgba(255, 140, 0, 0.15)", hoverinfo="skip")
                figure.data[-1].showlegend = False
    figure.update_layout(height=800, margin={"l": 40, "r": 20, "t": 60, "b": 20}, legend={"orientation": "h", "y": 1.08})
    return figure


def history_chart(history: dict[str, pd.Series]) -> go.Figure:
    figure = make_subplots(rows=3, cols=1, subplot_titles=list(TITLES.values()), vertical_spacing=0.09)
    for row, name in enumerate(TITLES, start=1):
        series = history[name]
        figure.add_trace(go.Scatter(x=series.index, y=series, mode="lines", line_color=PAST, showlegend=False), row, 1)
    figure.update_layout(height=800, margin={"l": 40, "r": 20, "t": 60, "b": 20})
    return figure
