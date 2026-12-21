# Radio coverage prediction models for a Network Digital Twin

This repository contains the Python functional models used in the paper:

> A. Zaki-Hindi, J.-S. Sottet, S. Kumar, I. Turcanu, S. Faye, "A Modular Network Digital Twin for Radio Coverage Prediction: From Theory to Practice", IEEE GLOBECOM 2025. DOI: [10.1109/GLOBECOM59602.2025.11431914](https://doi.org/10.1109/GLOBECOM59602.2025.11431914)

The paper presents a Network Digital Twin (NDT) aligned with ITU-T Rec. Y.3090. Its *basic models* describe the state of the network and are implemented in [GreyCat](https://greycat.ai/). Its *functional models* use that data to predict network behaviour, and run outside GreyCat in Python.

The functional models here predict indoor radio coverage. They are trained on the mean RSRP (Reference Signal Received Power) measured at a few locations, and predict it over the whole floor. The GreyCat implementation is available separately in [6GTWIN/SmartDataModel](https://github.com/6GTWIN/SmartDataModel).

## Contents

| File | Purpose |
| --- | --- |
| `gpr_rsrp_prediction.py` | Gaussian Process Regression (GPR) with an RBF kernel |
| `cnn_rsrp_prediction.py` | CNN-like neural network (MLP) |
| `extract_rsrp_from_logs.py` | Extracts RSRP samples from OpenAirInterface (OAI) gNB logs |
| `data/coordinates.json` | (x, y) position in metres of the 17 measurement locations, in order |

## Data

The RSRP measurements are not included. They were collected on a laboratory floor of about 46 m x 12 m, with an OAI-based 5G gNB (USRP B210, 3809.28 MHz, 40 MHz bandwidth) and a commercial phone. The phone stayed about two minutes at each location.

The models read one text file per location, `data/rsrp_values/RSRP_<i>.txt`, with one RSRP sample in dBm per line:

```
-114
-113
-113
```

Here `<i>` is the location index, from 1 to 17, in the same order as `data/coordinates.json`.

To create these files from OAI gNB logs, save the log of each location as `data/logs/<i>.log` and run:

```bash
python extract_rsrp_from_logs.py
```

The script looks for entries such as `RSRP -103 dBm`.

To use your own measurements, replace `data/coordinates.json` as well. If you do not have 17 locations, also change `N_LOCATIONS` in the extraction script, and set `N_TRAIN` in both model scripts to the number of training locations.

## Usage

```bash
pip install -r requirements.txt
python gpr_rsrp_prediction.py
python cnn_rsrp_prediction.py
```

Each script trains on locations 1 to 8, tests on locations 9 to 17, prints the error at each test location, and displays the predicted coverage map.

Tested with Python 3.9, NumPy 2.0.2, Matplotlib 3.9.4, scikit-learn 1.6.1 and PyTorch 2.8.0.

## Results

RMSE over the nine test locations, on the measurements used in the paper:

| Model | Paper (computed from Table II) | This code |
| --- | --- | --- |
| GPR | 4.40 dB | 4.40 dB |
| CNN | 4.34 dB | 4.44 dB |

- **GPR:** predictions match Table II to within 0.02 dB. scikit-learn may warn that kernel parameters are close to their upper bounds. This is expected with these settings.
- **CNN:** results depend on the random initialisation. The script uses a fixed seed (`SEED = 0`). Over 50 seeds, the RMSE ranged from 3.74 to 4.93 dB, with a mean of 4.21 dB.

## Citation

```bibtex
@inproceedings{zakihindi2025modular,
  author    = {Zaki-Hindi, Ayat and Sottet, Jean-S{\'e}bastien and Kumar, Sumit and Turcanu, Ion and Faye, S{\'e}bastien},
  title     = {A Modular Network Digital Twin for Radio Coverage Prediction: From Theory to Practice},
  booktitle = {IEEE Global Communications Conference (GLOBECOM)},
  year      = {2025},
  doi       = {10.1109/GLOBECOM59602.2025.11431914}
}
```

## Acknowledgment

The 6G-TWIN project has received funding from the Smart Networks and Services Joint Undertaking (SNS JU) under the European Union's Horizon Europe research and innovation program under Grant Agreement No 101136314.
