# CRMIP

A Python package for Capacitance-Resistance Modeling with Injector-Producer connectivity, including stepwise fitting, aquifer modeling, Gentil fractional flow, and liquid constraints.

## Installation

Install the package using pip:

```bash
pip install crmip
```

## Requirements

- Python >= 3.8
- numpy>=1.21.0
- pandas>=1.3.0
- matplotlib>=3.4.0
- seaborn>=0.11.0
- scipy>=1.7.0
- joblib>=1.0.0
- xlsxwriter>=3.0.0

## Usage

```python
import pandas as pd
from crmip.model import CRMIPModel

# Load data
df = pd.read_excel("data.xlsx", sheet_name="Data")
wc = pd.read_excel("data.xlsx", sheet_name="WC")
coords = pd.read_excel("data.xlsx", sheet_name="Location")
number_of_producer = 22

# Initialize model
model = CRMIPModel(
    days=df["Days"],
    date=df["Date"],
    inj_rates=df[df.columns[number_of_producer+2:]],
    prod_rates=df[df.columns[2:number_of_producer+2]],
    wc_data=wc[wc.columns[2:]]
)

# Run comparison models
model.run_comparison_models(
    verbose=True,
    trust_fit_kwargs={"optimizer_method": "trust-constr", "max_iter": 150, "max_time": 300},
    stepwise_kwargs={"optimizer_method": "trust-constr", "max_time_per_step": 50, "n_jobs": -1, "verbose": True},
    apply_liquid_constraint=True
)

# Plot results
model.plot_comparison_models()
model.plot_connectivity(method="static_noaq", well_coords=coords)
model.fit_gentil_fractional_flow(method="trust-constr", stepwise=True)
model.plot_gentil_oil_comparison(method="trust-constr", stepwise=True)
```

## Development

To install the package for development:

```bash
git clone https://github.com/yourusername/crmip.git
cd crmip
pip install -e .
```

Run tests using pytest:

```bash
pytest tests/
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.