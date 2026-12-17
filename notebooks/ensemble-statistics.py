# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Generate ensemble statistics files
#
# These are shorter outputs that can be included as part of the Git repo.

# %%
import matplotlib.pyplot as pl
import numpy as np
import pandas as pd

# %%
df = pd.read_csv('../output/climate_assessment_forced_v20260325.csv')

# %%
df

# %%
df.variable.unique()

# %%
scenarios = list(df.scenario.unique())

# %%
scenarios_mapping = {
    'SSP2 - Low Overshoot_a': 'LN',
    'SSP3 - High Emissions': 'H',
    'SSP2 - Medium Emissions': 'M',
    'SSP2 - Low Emissions': 'L',
    'SSP1 - Very Low Emissions': 'VL',
    'SSP5 - Medium-Low Emissions_a': 'HL',
    'SSP2 - Medium-Low Emissions': 'ML'
}

# %%
models = []
for scenario in scenarios:
    models.append(df.loc[df.scenario==scenario].model.unique()[0])

# %%
df.loc[df.variable=='Climate Assessment|Surface Temperature (GSAT)', '2004':'2023'].mean(axis=1)

# %%
colors = {
    "VL": "#1d3d8a",   # very low        (dark blue)
    "LN": "#3b7cc9",   # low overshoot   (blue)
    "L":  "#6bb5e8",   # low             (light blue)
    "ML": "#f5c242",   # medium-low      (yellow)
    "HL": "#e8852a",   # high overshoot  (orange)
    "M":  "#d43820",   # medium          (red)
    "H":  "#7a0c10",   # high            (dark red)
}

# %%
# create a table of quantiles
quantiles = np.array([0, 5, 10, 16, 25, 33, 50, 67, 75, 84, 90, 95, 100])
nq = len(quantiles)
ns = len(scenarios)
nt = 651  # don't hard code

mi = pd.MultiIndex.from_arrays(
    (
        list(np.repeat(models, nq)),
        list(np.repeat([scenarios_mapping[scenario] for scenario in scenarios], nq)),
        ['World'] * nq * ns,
        ['Climate Assessment|Surface Temperature (GSAT)'] * nq * ns,
        ['K'] * nq * ns,
        list(quantiles) * ns,
        ['fair-2.2.4'] * nq * ns,
        ['1.6.0-forced'] * nq * ns
    ), names = (
        'model',
        'scenario',
        'region',
        'variable',
        'unit',
        'percentile',
        'climate_model',
        'calibration'
    )
)

df_quantiles = pd.DataFrame(
    np.zeros((nq * ns, nt)), columns=np.arange(1850, 2501), index=mi)

irow = 0
for scenario in scenarios:
    for quantile in quantiles:
        df_quantiles.iloc[irow, :] = df.loc[
            (df.scenario==scenario) & 
            (df.variable=='Climate Assessment|Surface Temperature (GSAT)'),
            '1850':'2500'
        ].quantile(quantile/100, axis=0).values
        irow = irow + 1

# %%
df_quantiles

# %%
for scenario in scenarios:
    pl.fill_between(
        np.arange(1850, 2501), 
        df_quantiles.xs((scenarios_mapping[scenario], 5), level=('scenario', 'percentile')).values.squeeze(),
        df_quantiles.xs((scenarios_mapping[scenario], 95), level=('scenario', 'percentile')).values.squeeze(),
        color=colors[scenarios_mapping[scenario]],
        alpha=0.1
    );
    pl.plot(
        np.arange(1850, 2501), 
        df_quantiles.xs((scenarios_mapping[scenario], 50), level=('scenario', 'percentile')).values.squeeze(),
        color=colors[scenarios_mapping[scenario]]
    );
pl.xlim(2000, 2500)

# %%
df_quantiles.to_csv('../output/climate_assessment_forced_v20260325_quantiles.csv')
