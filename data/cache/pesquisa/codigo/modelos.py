"""Variaveis coletadas por modelo. Nomes como no armazem."""
N4=['cloud_cover','cloud_cover_low','cloud_cover_mid','cloud_cover_high']; UV=['wind_u_component_10m','wind_v_component_10m']; SD=['wind_speed_10m','wind_direction_10m']
BASE=['temperature_2m','relative_humidity_2m','precipitation','pressure_msl']
NIV=['temperature_850hPa','relative_humidity_850hPa','relative_humidity_700hPa','temperature_500hPa','geopotential_height_500hPa','geopotential_height_1000hPa','wind_u_component_850hPa','wind_v_component_850hPa','wind_u_component_500hPa','wind_v_component_500hPa']
GLOBAIS={
'ecmwf_ifs':['temperature_2m','dew_point_2m','precipitation','pressure_msl',*N4,*UV,'wind_gusts_10m','shortwave_radiation','cape','convective_inhibition','k_index','lightning_density','total_column_integrated_water_vapour','boundary_layer_height','soil_moisture_0_to_7cm','surface_temperature','showers','visibility'],
'ecmwf_ifs025':[*BASE,*N4,*UV,'wind_gusts_10m','shortwave_radiation','cape','total_column_integrated_water_vapour','soil_moisture_0_to_7cm','showers','surface_temperature',*NIV,'vertical_velocity_700hPa'],
'ecmwf_aifs025_single':[*BASE,*N4,*UV,'shortwave_radiation','showers',*NIV,'vertical_velocity_700hPa'],
'ncep_gfs013':['temperature_2m','relative_humidity_2m','precipitation',*N4,*UV,'shortwave_radiation','showers','total_column_integrated_water_vapour','boundary_layer_height','soil_moisture_0_to_10cm','surface_temperature','latent_heat_flux','sensible_heat_flux'],
'ncep_gfs025':['pressure_msl','wind_gusts_10m','cape','convective_inhibition','lifted_index','visibility',*NIV,'vertical_velocity_700hPa'],
'dwd_icon':[*BASE,*N4,*UV,'wind_gusts_10m','direct_radiation','diffuse_radiation','cape','showers','weather_code','soil_moisture_0_to_1cm',*NIV],
'dwd_icon_global_native':[*BASE,*N4,*UV,'wind_gusts_10m','direct_radiation','diffuse_radiation','cape','showers','weather_code','soil_moisture_0_to_1cm',*NIV],
'dwd_aicon_global_native':[*BASE,*UV],
'cmc_gem_gdps_15km':[*BASE,'cloud_cover',*SD,'wind_gusts_10m','shortwave_radiation','showers'],
'jma_gsm':[*BASE,*N4,*UV],
'meteofrance_arpege_world025':[*BASE,*N4,*UV,'wind_gusts_10m','shortwave_radiation','cape'],
'ukmo_global_deterministic_10km':[*BASE,*N4,*SD,'wind_gusts_10m','shortwave_radiation','cape','convective_inhibition','visibility'],
'cma_grapes_global':[*BASE,*N4,*UV,'wind_gusts_10m','shortwave_radiation','cape'],
'ncep_aigfs025':['temperature_2m','precipitation','pressure_msl',*UV],
'ncep_aigefs025_ensemble_mean':[v+s for v in ('temperature_2m','precipitation','pressure_msl',*UV) for s in ('','_spread')],
'ncep_hgefs025_ensemble_mean':[v+s for v in ('temperature_2m','precipitation','pressure_msl',*UV) for s in ('','_spread')],
}
_US=['new_york','los_angeles','KORD']; _EU=['london','berlin','oslo','LFPG','LEMD']
REGIONAIS={
'ncep_hrrr_conus':(['temperature_2m','relative_humidity_2m','precipitation','pressure_msl','cloud_cover',*UV,'wind_gusts_10m','cape','shortwave_radiation'],_US),
'ncep_nbm_conus':(['temperature_2m','relative_humidity_2m','precipitation','precipitation_probability','thunderstorm_probability','cloud_cover',*SD,'wind_gusts_10m'],_US),
'ukmo_uk_deterministic_2km':([*BASE,'cloud_cover',*SD,'wind_gusts_10m','shortwave_radiation','cape'],['london']),
'dwd_icon_eu':([*BASE,'cloud_cover',*UV,'wind_gusts_10m','direct_radiation','diffuse_radiation','cape'],_EU),
'dwd_icon_eu_native':([*BASE,'cloud_cover',*UV,'wind_gusts_10m','direct_radiation','diffuse_radiation','cape'],_EU),
'dwd_icon_d2':([*BASE,'cloud_cover',*UV,'wind_gusts_10m','direct_radiation','diffuse_radiation','cape'],['berlin']),
'dwd_icon_d2_native':([*BASE,'cloud_cover',*UV,'wind_gusts_10m','direct_radiation','diffuse_radiation','cape'],['berlin']),
'jma_msm':([*BASE,'cloud_cover',*UV,'shortwave_radiation'],['tokyo','RKSI']),
'metno_nordic_pp':([*BASE,'cloud_cover',*SD,'wind_gusts_10m','shortwave_radiation'],['oslo']),
'meteofrance_arpege_europe':([*BASE,'cloud_cover',*UV,'wind_gusts_10m'],_EU),
'knmi_harmonie_arome_europe':([*BASE,'cloud_cover',*SD,*UV,'wind_gusts_10m'],_EU),
'dmi_harmonie_arome_europe':([*BASE,'cloud_cover',*SD,*UV,'wind_gusts_10m'],_EU),
}

# Conjunto ampliado (modelo sem cidade fixa): lista curta, so modelos globais
POOLVARS={
'ecmwf_ifs025':[*BASE,'cloud_cover',*UV,'wind_gusts_10m','shortwave_radiation'],
'ncep_gfs013':['temperature_2m','relative_humidity_2m','precipitation','cloud_cover',*UV,'shortwave_radiation'],
'ncep_gfs025':['pressure_msl','wind_gusts_10m','cape'],
'dwd_icon':[*BASE,'cloud_cover',*UV,'wind_gusts_10m','direct_radiation','diffuse_radiation'],
'dwd_icon_global_native':[*BASE,'cloud_cover',*UV,'wind_gusts_10m','direct_radiation','diffuse_radiation'],
'cmc_gem_gdps_15km':[*BASE,'cloud_cover',*SD,'wind_gusts_10m','shortwave_radiation'],
'jma_gsm':[*BASE,'cloud_cover',*UV],
'meteofrance_arpege_world025':[*BASE,'cloud_cover',*UV,'wind_gusts_10m','shortwave_radiation'],
'ecmwf_aifs025_single':[*BASE,'cloud_cover',*UV,'shortwave_radiation'],
'cmc_gem_gdps':[*BASE,'cloud_cover',*UV,*SD,'wind_gusts_10m','shortwave_radiation'],
}
