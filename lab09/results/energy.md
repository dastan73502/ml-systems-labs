CodeCarbon `OfflineEmissionsTracker(country_iso_code='POL')`, CPU model reported by CodeCarbon: Intel(R) Xeon(R) Processor @ 2.30GHz. CPU power used by the estimate: 7.2 W; grid intensity 589 g CO2/kWh.

| run | what | time, s | energy, Wh | CO2-eq, g | J per sample | mg CO2 per sample |
|---|---|---:|---:|---:|---:|---:|
| training | student CNN, 2 epochs, batch 128, Adam | 15.7 | 0.076 | 0.045 | 0.0025 | 0.0004 |
| inference_b1 | 10,000 test images, batch 1 | 1.6 | 0.008 | 0.005 | 0.0029 | 0.0005 |
| inference_b64 | 10,000 test images, batch 64 | 0.7 | 0.004 | 0.002 | 0.0013 | 0.0002 |
