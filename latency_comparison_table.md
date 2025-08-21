# Latency Comparison Table

## Causal Discovery Algorithms (Input Dimension = 82)

| Method       | PC      | FCI     | PC_Stable | FCI_Stable |
|--------------|---------|---------|-----------|------------|
| Latency (ms) | 2230.72±27.94 | 999.09±16.27 | 2226.39±20.41 | 995.52±15.82 |

## Time Series Forecasting Algorithms (Input Dimension = 82, Predicted Length = 6)

| Method       | iTransformer |
|--------------|--------------|
| Latency (ms) | 0.9174±0.0478 |

## Complete Comparison Table

| Method       | CaDRe  | TDRL   | CARD  | FITS   | MICN   | iTransformer | TimesNet | Autoformer | PC      | FCI     | PC_Stable | FCI_Stable | CDNOD   |
|--------------|--------|--------|-------|--------|--------|--------------|----------|------------|---------|---------|-----------|------------|---------|
| Latency (ms) | 1.0952±0.2032 | 0.9735±0.1255| 2.620±0.9321 | 1.9532±0.8736 | 4.3154±1.3674 | 0.9174±0.0478 | 11.8669±2.8950  | 8.4141±3.386 | 2230.72±27.94 | 999.09±16.27 | 2226.39±20.41 | 995.52±15.82 | 2242.88±27.14 |

## Notes

- **Causal Discovery Algorithms**: Tested with 82 variables, 200-500 samples
- **iTransformer**: Tested with input dimension 82, predicted length 6, batch size 1
- **PC, FCI, and CDNOD**: Significantly slower due to their computational complexity (constraint-based causal discovery)
- **CDNOD**: Context-dependent causal discovery for nonstationary data
- **iTransformer**: Very fast inference time suitable for real-time applications
- **All measurements**: Mean ± Standard Deviation in milliseconds

## Performance Ranking (Fastest to Slowest)

1. **iTransformer**: 0.9174±0.0478 ms
2. **TDRL**: 0.9735±0.1255 ms  
3. **CaDRe**: 1.0952±0.2032 ms
4. **FITS**: 1.9532±0.8736 ms
5. **CARD**: 2.620±0.9321 ms
6. **MICN**: 4.3154±1.3674 ms
7. **Autoformer**: 8.4141±3.386 ms
8. **TimesNet**: 11.8669±2.8950 ms
9. **FCI**: 999.09±16.27 ms (causal discovery)
10. **PC**: 2230.72±27.94 ms (causal discovery) 