# ⚡ Partial Discharge: Modelling, Classification, Location and Mitigation

A MATLAB/Simulink project for partial discharge (PD) in high-voltage insulation:

1. **Model** PD with an equivalent circuit in Simscape
2. **Classify** PD types (corona, surface, internal, noise) with a neural network, reaching **95% test accuracy**
3. **Locate** the PD site along a cable with time-domain reflectometry (TDR), to within **0.02 m**
4. **Mitigate** the voltage stress that triggers PD with a source-side filter

Partial discharge is a small electrical breakdown inside or on the surface of insulation. Left alone, it slowly erodes the insulation and is a leading cause of cable, transformer and machine failures. Recognising the **type** of discharge tells engineers how serious it is and where to look.

---

## 1. Model development: PD equivalent circuit

`model/My_PD_Generator_Design.slx` models a void inside insulation with the classic **three-capacitor (a-b-c) model**:

- **C<sub>c</sub>**: the gas-filled void
- **C<sub>b</sub>**: healthy insulation in series with the void
- **C<sub>a</sub>**: the rest of the healthy insulation
- **Coupling capacitor and measuring resistor**: the measuring circuit, as in IEC 60270

An **AC voltage source** stresses the insulation, and a **switch** across the void represents the discharge when the void voltage exceeds its inception level. Current and voltage sensors record the resulting PD pulses.

*Simscape Electrical blocks:* AC Voltage Source, Capacitors, Resistor, Switch, Current and Voltage Sensors, Solver Configuration.

---

## 2. Classification of PD types

### 2.1 Dataset (`Step1_Generate_PD_Dataset.m`)
A balanced dataset of **800 simulated PD events, 200 per class**, each described by three pulse parameters:

| Class | Amplitude (p.u.) | Phase angle | Pulse width |
|---|---|---|---|
| **Corona** | 0.5 – 1.0 | clustered near 90° and 270° (voltage peaks) | 40 – 70 ns |
| **Surface** | 0.4 – 0.9 | wide bands in both half-cycles | 80 – 150 ns |
| **Internal (void)** | 0.6 – 1.2 | spread across the cycle | 20 – 50 ns |
| **Noise** | 0.05 – 0.5 | random | 5 – 50 ns |

![Synthetic PD dataset](figures/dataset.png)

### 2.2 Pre-processing (`Step2_Preprocessing.m`)
Z-score normalisation, feature distributions and a Pearson correlation check. The correlations between the three features are low, so each one carries independent information.

### 2.3 Neural network classifier (`Step3_NeuralNetwork_Classification.m`)

**Architecture (MLP):** 3 inputs → Dense 16 + ReLU → Dropout 0.1 → Dense 8 + ReLU → Dense 4 + Softmax

**Training method:**
- **Stratified split** 70 / 15 / 15 (train / validation / independent test)
- Normalisation fitted **on the training set only**, so no test data leaks into training
- **5-fold stratified cross-validation** inside the training set
- Adam optimiser, learning rate 0.001, mini-batch 32, up to 200 epochs, best-validation model kept

![Training progress](figures/training_progress.png)

### 2.4 Results (independent test set, 120 events)

| Metric | Value |
|---|---|
| 5-fold CV accuracy | **95.5 % ± 1.8 %** |
| Test accuracy | **95.0 %** |
| Macro precision / recall / F1 | 95.1 % / 95.0 % / 95.0 % |
| ROC AUC (per class) | 0.983 – 0.994 |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Corona | 87.5 % | 93.3 % | 90.3 % |
| Surface | 100 % | 100 % | 100 % |
| Internal | 92.9 % | 86.7 % | 89.7 % |
| Noise | 100 % | 100 % | 100 % |

<p>
<img src="figures/confusion_matrix.png" width="48%" alt="Confusion matrix">
<img src="figures/roc_curves.png" width="48%" alt="ROC curves">
</p>

Surface discharge and noise are separated perfectly. The only confusion is between **corona and internal** PD, whose amplitude and pulse-width ranges overlap. Adding features such as pulse rise time or PRPD pattern shape is the next step to separate them.

This work was presented as *«Нейросетевая классификация типов частичных разрядов в высоковольтной изоляции по параметрам импульсов»* (VI «Бутаковские чтения», Tomsk Polytechnic University, 2026).

---

## 3. Locating the PD: time-domain reflectometry

`location/partial_discharge_locator.m` estimates **where along a cable** the discharge happened.

A PD pulse travels along the cable and is reflected. The time between the direct pulse and its reflection gives the distance:

$$ d = \frac{v \cdot \Delta t}{2}, \qquad v = v_p \cdot c $$

- **Inputs:** velocity of propagation (default 0.66 c, typical for power cable), cable length, sampling rate (default 1 GHz), PD position
- Simulates the direct and reflected pulses with attenuation, a reflection coefficient and noise
- Detects both peaks, computes Δt and the distance, and reports the error against the true position
- **Plots:** time domain, distance domain, repeated measurements and a cable layout
- Results can be exported to a text file

**Result (100 m cable, PD at 30 m):**

| | Value |
|---|---|
| Measured delay | 303.23 ns |
| Estimated distance | **30.02 m** |
| Error | **0.02 m (0.07 %)** |
| Distance resolution | 0.10 m |

![TDR location](figures/tdr_location.png)

---

## 4. Mitigation: source-side filtering

Fast voltage edges (high dv/dt) from inverters and variable-frequency drives raise the stress on insulation and trigger PD. Filtering them at the source lowers the risk.

`model/PD_Mitigation.slx`:
- A **100 V, 50 Hz** sine wave plus a **30 V, 2 kHz pulse train** gives a distorted supply
- A **second-order low-pass filter**, H(s) = 1 / (10⁻⁴s² + 10⁻³s + 1), removes the fast edges
- A scope compares the voltage before and after filtering

---

## Project structure

```
├── classification/
│   ├── Step1_Generate_PD_Dataset.m           # 800-event, 4-class dataset
│   ├── Step2_Preprocessing.m                 # normalisation, feature analysis
│   └── Step3_NeuralNetwork_Classification.m  # MLP, cross-validation, metrics, ROC
├── location/
│   └── partial_discharge_locator.m           # TDR PD location
├── model/
│   ├── My_PD_Generator_Design.slx            # Simscape PD equivalent circuit
│   └── PD_Mitigation.slx                     # Simulink source-filter model
└── figures/                                  # result figures
```

## How to run

Requires **MATLAB R2024b or later** with the Deep Learning and Signal Processing Toolboxes, plus Simulink and Simscape Electrical for the `.slx` models.

```matlab
cd classification
Step1_Generate_PD_Dataset
Step2_Preprocessing
Step3_NeuralNetwork_Classification

cd ../location
partial_discharge_locator   % press Enter to accept the defaults
```

Open the `.slx` files in Simulink and press **Run**.

> The data is simulated with fixed random seeds, so the results above are reproducible. Validating the model on measured PD data from a laboratory or field test is planned future work.

## Tech
MATLAB · Simulink · Simscape Electrical · Deep Learning Toolbox · Neural networks · Cross-validation · ROC analysis · Time-domain reflectometry

---

**Author:** Biruk Lopiso Adore · Icon Solutions
MSc Electrical Power Engineering, Kazan National Research Technological University
GitHub: [@BIRUKLOPISO](https://github.com/BIRUKLOPISO)
