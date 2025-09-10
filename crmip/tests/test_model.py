import pytest
import pandas as pd
import numpy as np
from crmip.model import CRMIPModel

@pytest.fixture
def sample_data():
    days = np.array([0, 30, 60, 90])
    date = pd.to_datetime(["2023-01-01", "2023-02-01", "2023-03-01", "2023-04-01"])
    inj_rates = pd.DataFrame({
        "INJ1": [100, 110, 120, 130],
        "INJ2": [200, 210, 220, 230]
    })
    prod_rates = pd.DataFrame({
        "PROD1": [50, 55, 60, 65],
        "PROD2": [100, 110, 120, 130]
    })
    wc_data = pd.DataFrame({
        "PROD1": [0.2, 0.25, 0.3, 0.35],
        "PROD2": [0.4, 0.45, 0.5, 0.55]
    })
    well_coords = pd.DataFrame({
        "Well": ["INJ1", "INJ2", "PROD1", "PROD2"],
        "X": [0, 100, 50, 150],
        "Y": [0, 0, 50, 50]
    })
    return days, date, inj_rates, prod_rates, wc_data, well_coords

def test_model_initialization(sample_data):
    days, date, inj_rates, prod_rates, wc_data, _ = sample_data
    model = CRMIPModel(days, date, inj_rates, prod_rates, wc_data)
    assert model.T == 4
    assert model.n_inj == 2
    assert model.n_prod == 2
    assert np.array_equal(model.days, days)
    assert np.array_equal(model.I, inj_rates.values)
    assert np.array_equal(model.Qobs, prod_rates.values)
    assert np.array_equal(model.WCobs, wc_data.values)

def test_fit_and_simulate(sample_data):
    days, date, inj_rates, prod_rates, wc_data, _ = sample_data
    model = CRMIPModel(days, date, inj_rates, prod_rates, wc_data)
    results = model.fit(max_iter=10, max_time=30)
    assert "trust-constr" in results
    sim_results = model.simulate_all("trust-constr")
    assert "liq" in sim_results
    assert sim_results["liq"].shape == prod_rates.shape

def test_add_aquifers(sample_data):
    days, date, inj_rates, prod_rates, wc_data, _ = sample_data
    model = CRMIPModel(days, date, inj_rates, prod_rates, wc_data)
    aquifers, aquifer_indices = model.add_constant_aquifers_per_producer()
    assert len(aquifers) == len(prod_rates.columns)
    assert len(aquifer_indices) == len(prod_rates.columns)
    assert model.n_inj == 4  # Original 2 injectors + 2 aquifers

def test_gentil_fractional_flow(sample_sample_data):
    days, date, inj_rates, prod_rates, wc_data, _ = sample_data
    model = CRMIPModel(days, date, inj_rates, prod_rates, wc_data)
    model.fit(max_iter=10, max_time=30)
    gentil_params = model.fit_gentil_fractional_flow(method="trust-constr", stepwise=False)
    assert len(gentil_params) == len(prod_rates.columns)
    for prod in prod_rates.columns:
        assert prod in gentil_params
        assert isinstance(gentil_params[prod], tuple)
        assert len(gentil_params[prod]) == 2