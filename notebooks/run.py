# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as pl
import xarray as xr

from fair import FAIR
from fair.interface import fill, initialise
from fair.io import read_properties

# %%
future = pd.read_csv('../output/future_emissions_cleaned.csv')

# %%
future.loc[future.variable=='Halon-1202'].index

# %%
future = future.drop(index=future.loc[future.variable=='Halon-1202'].index)

# %%
future = future.drop(index=future.loc[future.variable=='Emissions|CO2|Gross Positive Emissions'].index)

# %%
future = future.drop(index=future.loc[future.variable=='Emissions|CO2|Gross Removals'].index)

# %%
emitted_species = list(future.variable.unique())

# %%
scenarios = list(future.scenario.unique())

# %%
scenarios

# %%
n_scen = len(scenarios)

# %%
df_solar = pd.read_csv('../data/forcing/solar_forcing_timebounds_cmip7.csv', index_col='year')
df_volcanic = pd.read_csv('../data/forcing/volcanic_forcing_timebounds_cmip7.csv', index_col='Year')
df_irrigation = pd.read_csv('../data/forcing/irrigation_forcing_timebounds_cmip7.csv', index_col=0)
df_landuse = pd.read_csv('../data/forcing/land_use_forcing_timebounds_cmip7.csv', index_col=0)

# %%
solar_forcing = np.zeros(752)
volcanic_forcing = np.zeros(752)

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
volcanic_forcing = df_volcanic["volcanic_erf_rel_1850-2021"].loc[1750:2501].values
solar_forcing = df_solar["solar_erf_rel_1850-2019"].loc[1750:2501].values

# %% [markdown]
# ## With internal variability

# %%
f = FAIR(ch4_method="Thornhill2021")

f.define_time(1750, 2501, 1)
f.define_scenarios(scenarios)

species, properties = read_properties(
    "../data/fair_parameters_1.6.0/"
    "species_configs_properties.csv",
)

f.define_species(species, properties)
df_configs = pd.read_csv(
    "../data/fair_parameters_1.6.0/"
    "calibrated_constrained_parameters.csv",
    index_col=0,
)

valid_all = df_configs.index

f.define_configs(valid_all)
f.allocate()

# %%
for scenario in scenarios:
    for specie in emitted_species:
        f.emissions.loc[dict(timepoints=np.arange(1750.5, 2501), scenario=scenario, specie=specie)] = (
            future.loc[(future.variable==specie) & (future.scenario==scenario), '1750.0':].T
        )
    f.forcing.loc[dict(scenario=scenario, specie='Land use')] = (
        df_landuse.loc[1750:2501, scenarios_mapping[scenario]].values[:, None] * df_configs["forcing_scale[Land use]"].values.squeeze()
    )
    f.forcing.loc[dict(scenario=scenario, specie='Irrigation')] = (
        df_irrigation.loc[1750:2501, scenarios_mapping[scenario]].values[:, None] * df_configs["forcing_scale[Irrigation]"].values.squeeze()
    )

# %%
fill(
    f.forcing,
    volcanic_forcing[:, None, None] * df_configs["forcing_scale[Volcanic]"].values.squeeze(),
    specie="Volcanic",
)
fill(
    f.forcing,
    solar_forcing[:, None, None] * df_configs["forcing_scale[Solar]"].values.squeeze(),
    specie="Solar",
)

# %%
f.fill_species_configs(
    "../data/fair_parameters_1.6.0/species_configs_properties.csv",
)
f.override_defaults(
    "../data/fair_parameters_1.6.0/calibrated_constrained_parameters.csv",
)

# %%
initialise(f.concentration, f.species_configs["baseline_concentration"])
initialise(f.forcing, 0)
initialise(f.temperature, 0)
initialise(f.cumulative_emissions, 0)
initialise(f.airborne_emissions, 0)

# %%
f.run()

# %%
weights = np.zeros((752, n_scen, 841))
weights[100, :, :] = 0.5
weights[101:151, :, :] = 1
weights[151, :, :] = 0.5
weights = xr.DataArray(
    weights, 
    dims=f.temperature.sel(layer=0).dims, 
    coords=f.temperature.sel(layer=0).coords
)
temperature_baseline_1850_1900 = (
    f.temperature.sel(layer=0) - f.temperature.sel(layer=0).weighted(weights).mean(dim="timebounds")
)

# %%
pl.plot(temperature_baseline_1850_1900.median(dim="config"))

# %%
pl.plot(temperature_baseline_1850_1900.median(dim="config"))

# %%
pl.plot((
    f.temperature.sel(layer=0) -
    f.temperature.sel(timebounds = np.arange(1850, 1902), layer=0).mean(dim="timebounds")
).median(dim="config"))

# %%
pl.plot(f.forcing_sum.median(dim="config"))

# %%
pl.plot(f.temperature.sel(layer=0, config=valid_all[0]))

# %%
(
    temperature_baseline_1850_1900
).median(dim="config").max(dim="timebounds")

# %%
pl.plot(temperature_baseline_1850_1900.sel(scenario=scenarios[0]));

# %%
mod_scens = future.loc[0::55, "model":"scenario"].values
mod_scens

# %%
scen_mods = {mod_scen[1]:mod_scen[0] for mod_scen in mod_scens}

# %%
scen_mods

# %% [markdown]
# Fill in the data 
#
# The next few cells get repeated with the variables of interest

# %%
mi = []
for scenario in scenarios:
    for config in valid_all:
        ix = (
            scen_mods[scenario], 
            scenario, 
            'World', 
            'Climate Assessment|Surface Temperature (GSAT)',
            'K',
            config,
            'fair-2.2.4',
            '1.6.0-full',
            '1850-1900 mean zero',
        )
        mi.append(ix)

# %%
index = pd.MultiIndex.from_tuples(mi, names=['model', 'scenario', 'region', 'variable', 'unit', 'ensemble_member', 'climate_model', 'calibration', 'baseline'])

# %%
temp_out_data = np.ones((752, 841*n_scen))*np.nan
irow = 0
for scenario in scenarios:
    # for config in valid_all:
    temp_out_data[:, irow:irow+841] = temperature_baseline_1850_1900.sel(scenario=scenario, config=valid_all)
    irow = irow + 841

# %%
temp_out_data

# %%
temp_out = pd.DataFrame(temp_out_data.T, index=index, columns=np.arange(1750, 2502))

# %%
temp_out

# %%
mi = []
for scenario in scenarios:
    for config in valid_all:
        ix = (
            scen_mods[scenario], 
            scenario, 
            'World', 
            'Climate Assessment|Effective Radiative Forcing',
            'W/m2',
            config,
            'fair-2.2.4',
            '1.6.0-full',
            '1750 zero',
        )
        mi.append(ix)

# %%
index = pd.MultiIndex.from_tuples(mi, names=['model', 'scenario', 'region', 'variable', 'unit', 'ensemble_member', 'climate_model', 'calibration', 'baseline'])

# %%
forcing_out_data = np.ones((752, 841*n_scen))*np.nan
irow = 0
for scenario in scenarios:
    # for config in valid_all:
    forcing_out_data[:, irow:irow+841] = f.forcing_sum.sel(scenario=scenario, config=valid_all)
    irow = irow + 841

# %%
forcing_out = pd.DataFrame(forcing_out_data.T, index=index, columns=np.arange(1750, 2502))

# %%
forcing_out

# %%
mi = []
for scenario in scenarios:
    for config in valid_all:
        ix = (
            scen_mods[scenario], 
            scenario, 
            'World', 
            'Climate Assessment|Top of Atmosphere Energy Imbalance',
            'W/m2',
            config,
            'fair-2.2.4',
            '1.6.0-full',
            '1750 zero',
        )
        mi.append(ix)

index = pd.MultiIndex.from_tuples(mi, names=['model', 'scenario', 'region', 'variable', 'unit', 'ensemble_member', 'climate_model', 'calibration', 'baseline'])
toa_out_data = np.ones((752, 841*n_scen))*np.nan
irow = 0
for scenario in scenarios:
    # for config in valid_all:
    toa_out_data[:, irow:irow+841] = f.toa_imbalance.sel(scenario=scenario, config=valid_all, timebounds=np.arange(1750, 2502))
    irow = irow + 841
toa_out = pd.DataFrame(toa_out_data.T, index=index, columns=np.arange(1750, 2502))
toa_out

# %%
data_out = pd.concat(
    (
        temp_out, 
        toa_out,
        forcing_out, 
    )
)

# %%
data_out

# %%
os.makedirs('../output', exist_ok=True)

# %%
data_out.to_csv('../output/climate_assessment_full.csv')

# %% [markdown]
# ## Without internal variability

# %%
f = FAIR(ch4_method="Thornhill2021")

f.define_time(1750, 2501, 1)
f.define_scenarios(scenarios)

species, properties = read_properties(
    "../data/fair_parameters_1.6.0/"
    "species_configs_properties.csv",
)

f.define_species(species, properties)
df_configs = pd.read_csv(
    "../data/fair_parameters_1.6.0/"
    "calibrated_constrained_parameters.csv",
    index_col=0,
)

valid_all = df_configs.index

f.define_configs(valid_all)
f.allocate()

# %%
for scenario in scenarios:
    for specie in emitted_species:
        f.emissions.loc[dict(timepoints=np.arange(1750.5, 2501), scenario=scenario, specie=specie)] = (
            future.loc[(future.variable==specie) & (future.scenario==scenario), '1750.0':].T
        )
    f.forcing.loc[dict(scenario=scenario, specie='Land use')] = (
        df_landuse.loc[1750:2501, scenarios_mapping[scenario]].values[:, None] * df_configs["forcing_scale[Land use]"].values.squeeze()
    )
    f.forcing.loc[dict(scenario=scenario, specie='Irrigation')] = (
        df_irrigation.loc[1750:2501, scenarios_mapping[scenario]].values[:, None] * df_configs["forcing_scale[Irrigation]"].values.squeeze()
    )

# %%
fill(
    f.forcing,
    volcanic_forcing[:, None, None] * df_configs["forcing_scale[Volcanic]"].values.squeeze(),
    specie="Volcanic",
)
fill(
    f.forcing,
    solar_forcing[:, None, None] * df_configs["forcing_scale[Solar]"].values.squeeze(),
    specie="Solar",
)

# %%
f.fill_species_configs(
    "../data/fair_parameters_1.6.0/species_configs_properties.csv",
)
f.override_defaults(
    "../data/fair_parameters_1.6.0/calibrated_constrained_parameters.csv",
)

# %%
fill(f.climate_configs['stochastic_run'], False)

# %%
initialise(f.concentration, f.species_configs["baseline_concentration"])
initialise(f.forcing, 0)
initialise(f.temperature, 0)
initialise(f.cumulative_emissions, 0)
initialise(f.airborne_emissions, 0)

# %%
f.run()

# %%
weights = np.zeros((752, n_scen, 841))
weights[100, :, :] = 0.5
weights[101:151, :, :] = 1
weights[151, :, :] = 0.5
weights = xr.DataArray(
    weights, 
    dims=f.temperature.sel(layer=0).dims, 
    coords=f.temperature.sel(layer=0).coords
)
temperature_baseline_1850_1900 = (
    f.temperature.sel(layer=0) - f.temperature.sel(layer=0).weighted(weights).mean(dim="timebounds")
)

# %%
pl.plot(temperature_baseline_1850_1900.median(dim="config"))

# %%
pl.plot((
    f.temperature.sel(layer=0) -
    f.temperature.sel(timebounds = np.arange(1850, 1902), layer=0).mean(dim="timebounds")
).median(dim="config"))

# %%
pl.plot(f.forcing_sum.median(dim="config"))

# %%
pl.plot(f.temperature.sel(layer=0, config=valid_all[0]))

# %%
(
    temperature_baseline_1850_1900
).median(dim="config").max(dim="timebounds")

# %%
pl.plot(temperature_baseline_1850_1900.sel(scenario=scenarios[0]));

# %%
mod_scens = future.loc[0::55, "model":"scenario"].values
mod_scens

# %%
scen_mods = {mod_scen[1]:mod_scen[0] for mod_scen in mod_scens}

# %%
scen_mods

# %%
mi = []
for scenario in scenarios:
    for config in valid_all:
        ix = (
            scen_mods[scenario], 
            scenario, 
            'World', 
            'Climate Assessment|Surface Temperature (GSAT)',
            'K',
            config,
            'fair-2.2.4',
            '1.6.0-full',
            '1850-1900 mean zero',
        )
        mi.append(ix)

# %%
index = pd.MultiIndex.from_tuples(mi, names=['model', 'scenario', 'region', 'variable', 'unit', 'ensemble_member', 'climate_model', 'calibration', 'baseline'])

# %%
temp_out_data = np.ones((752, 841*n_scen))*np.nan
irow = 0
for scenario in scenarios:
    # for config in valid_all:
    temp_out_data[:, irow:irow+841] = temperature_baseline_1850_1900.sel(scenario=scenario, config=valid_all)
    irow = irow + 841

# %%
temp_out_data

# %%
temp_out = pd.DataFrame(temp_out_data.T, index=index, columns=np.arange(1750, 2502))

# %%
temp_out

# %%
mi = []
for scenario in scenarios:
    for config in valid_all:
        ix = (
            scen_mods[scenario], 
            scenario, 
            'World', 
            'Climate Assessment|Effective Radiative Forcing',
            'W/m2',
            config,
            'fair-2.2.4',
            '1.6.0-full',
            '1750 zero',
        )
        mi.append(ix)

# %%
index = pd.MultiIndex.from_tuples(mi, names=['model', 'scenario', 'region', 'variable', 'unit', 'ensemble_member', 'climate_model', 'calibration', 'baseline'])

# %%
forcing_out_data = np.ones((752, 841*n_scen))*np.nan
irow = 0
for scenario in scenarios:
    # for config in valid_all:
    forcing_out_data[:, irow:irow+841] = f.forcing_sum.sel(scenario=scenario, config=valid_all)
    irow = irow + 841

# %%
forcing_out = pd.DataFrame(forcing_out_data.T, index=index, columns=np.arange(1750, 2502))

# %%
forcing_out

# %%
mi = []
for scenario in scenarios:
    for config in valid_all:
        ix = (
            scen_mods[scenario], 
            scenario, 
            'World', 
            'Climate Assessment|Top of Atmosphere Energy Imbalance',
            'W/m2',
            config,
            'fair-2.2.4',
            '1.6.0-full',
            '1750 zero',
        )
        mi.append(ix)

index = pd.MultiIndex.from_tuples(mi, names=['model', 'scenario', 'region', 'variable', 'unit', 'ensemble_member', 'climate_model', 'calibration', 'baseline'])
toa_out_data = np.ones((752, 841*n_scen))*np.nan
irow = 0
for scenario in scenarios:
    # for config in valid_all:
    toa_out_data[:, irow:irow+841] = f.toa_imbalance.sel(scenario=scenario, config=valid_all, timebounds=np.arange(1750, 2502))
    irow = irow + 841
toa_out = pd.DataFrame(toa_out_data.T, index=index, columns=np.arange(1750, 2502))
toa_out

# %%
data_out = pd.concat(
    (
        temp_out, 
        toa_out,
        forcing_out, 
    )
)

# %%
data_out

# %%
os.makedirs('../output', exist_ok=True)

# %%
data_out.to_csv('../output/climate_assessment_forced.csv')

# %%
