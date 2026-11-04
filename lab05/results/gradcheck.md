# Gradient check: engine vs PyTorch autograd vs central differences

Central differences with eps = 1e-06, PyTorch in float64.

## Expression with + * ** / tanh exp log relu sigmoid

Forward value: engine -1.101366530517, torch -1.101366530517

| param | engine | torch | numeric | abs err vs torch | abs err vs numeric |
|---|---:|---:|---:|---:|---:|
| a | -2.8994567955 | -2.8994567955 | -2.8994567951 | 0.00e+00 | 3.55e-10 |
| b | 1.4761813058 | 1.4761813058 | 1.4761813061 | 4.44e-16 | 2.47e-10 |
| c | 1.1896774854 | 1.1896774854 | 1.1896774852 | 2.22e-16 | 2.11e-10 |

## Gradient accumulation

- Node used three times, y = a*a + 2a + a at a = 3: engine 9.0, torch 9.0, expected 9.0.
- Two backward calls on b*b at b = 2 without zeroing: engine 4.0 then 8.0, torch 8.0. Gradients add up, so `zero_grad` is required before each step.

## MLP 2-8-8-1, BCE with logits, 16 make_moons points

- Parameters: 105
- Loss: engine 0.613427149304, torch 0.613427149304
- Max abs error vs torch over all parameters: 4.16e-17
- Max abs error vs numeric: 1.53e-10, max relative error: 9.35e-08
